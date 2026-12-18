# Copyright 2025 Yongchao Wu
# This file is part of the TorchNEP project.
# TorchNEP is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# TorchNEP is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# You should have received a copy of the GNU General Public License
# along with TorchNEP.  If not, see <http://www.gnu.org/licenses/>.

"""
NEP training with PyTorch — single-GPU / CPU entry point.

Use ``train_nep`` launched with plain ``python`` for one-GPU, CPU, or Mac
workloads. For multi-GPU training, use ``train_nep_sharded`` launched with
``torchrun`` — it shards the dataset across ranks so each GPU only holds
1/world_size of the structures, enabling datasets much larger than any one
card's memory.

    # single GPU / CPU / Mac
    python run_train.py                        # calls train_nep(...)

    # multi-GPU, single node
    torchrun --standalone --nproc_per_node=N run_train.py   # train_nep_sharded

    # multi-node (via SLURM)
    see example/run_multi_node.sbatch
"""

import contextlib
from copy import deepcopy
import hashlib
from itertools import islice
import math
import os
import platform
import time
import warnings
import torch
import numpy as np
from datetime import datetime
from typing import List, Dict, Optional
from torch.optim.swa_utils import AveragedModel

from .model import NEPModel, slim_model, gpumd_init_parameters
from .virial import virial_for_loss, virial_for_stress
from .data import (read_xyz, parse_nep_in, valid_split_indices, grouped_validation_indices,
                   stratified_split_indices, build_neighbor_list_np, validate_soc_rotation_every)
from . import ops
from . import __version__
from .predict import predict_from_store
from .spin_schema import resolve_spin_walls, slim_type_config
from .response_training import (
    balanced_group_step_batches,
    check_response_training,
    evaluate_response_loss,
    select_response_frames,
    configure_response_store,
    response_checkpoint_fields,
    response_from_store,
)


# ---------------------------------------------------------------------------
# Banner & environment info
# ---------------------------------------------------------------------------

_BANNER = r"""
████████╗ ██████╗ ██████╗  ██████╗██╗  ██╗███╗   ██╗███████╗██████╗
╚══██╔══╝██╔═══██╗██╔══██╗██╔════╝██║  ██║████╗  ██║██╔════╝██╔══██╗
   ██║   ██║   ██║██████╔╝██║     ███████║██╔██╗ ██║█████╗  ██████╔╝
   ██║   ██║   ██║██╔══██╗██║     ██╔══██║██║╚██╗██║██╔══╝  ██╔═══╝
   ██║   ╚██████╔╝██║  ██║╚██████╗██║  ██║██║ ╚████║███████╗██║
   ╚═╝    ╚═════╝ ╚═╝  ╚═╝ ╚═════╝╚═╝  ╚═╝╚═╝  ╚═══╝╚══════╝╚═╝
"""

_AUTHOR = "Yongchao Wu, yongchao.wu@aalto.fi"


def _backend_info(dev: torch.device, world_size: int = 1) -> List[str]:
    """Describe compute backend for the startup banner.

    ``world_size`` is used by ``train_nep_sharded`` to surface DDP info;
    single-GPU ``train_nep`` keeps the default of 1.

    PyTorch-ROCm exposes AMD GPUs through the ``torch.cuda`` namespace, so
    the cuda branch also handles ROCm. Intel GPUs use ``torch.xpu``.
    """
    lines = []
    if dev.type == "cuda":
        n_visible = torch.cuda.device_count()
        is_rocm = getattr(torch.version, "hip", None) is not None
        tag = "ROCm" if is_rocm else "CUDA"
        if world_size > 1:
            lines.append(f"Backend  : {tag} (DDP, {world_size} processes)")
        else:
            lines.append(f"Backend  : {tag}")
        names = {torch.cuda.get_device_name(i) for i in range(n_visible)}
        name_str = ", ".join(sorted(names))
        total_gb = sum(torch.cuda.get_device_properties(i).total_memory
                       for i in range(n_visible)) / 1e9
        lines.append(f"Devices  : {n_visible} x {name_str}  ({total_gb:.1f} GB total)")
    elif dev.type == "xpu":
        n_visible = torch.xpu.device_count()
        lines.append(f"Backend  : XPU (Intel){' (DDP, ' + str(world_size) + ' processes)' if world_size > 1 else ''}")
        names = {torch.xpu.get_device_name(i) for i in range(n_visible)}
        lines.append(f"Devices  : {n_visible} x {', '.join(sorted(names))}")
    elif dev.type == "mps":
        lines.append("Backend  : MPS (Apple Silicon)")
    else:
        lines.append(f"Backend  : CPU ({platform.processor() or platform.machine()})")
    lines.append(f"PyTorch  : {torch.__version__}")
    return lines


def _default_device() -> str:
    """Select best available device: CUDA/ROCm -> XPU -> MPS -> CPU.

    PyTorch-ROCm routes AMD GPUs through the cuda namespace, so the cuda
    probe catches both. Other torch backends (e.g. XPU for Intel) are
    detected if their namespace is present and reports an available device.
    """
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def format_config_summary(config: dict) -> List[str]:
    """Render the parsed nep.in config as printable lines.

    Each value is prefixed with ``(input)`` if it appeared in nep.in or
    ``(default)`` if ``parse_nep_in`` filled it in. Helps users verify the
    parameters their run is actually using.

    Reads ``config["_explicit"]`` (the set of keys present in nep.in before
    defaults were applied); falls back to "(input)" for everything if that
    marker is absent.
    """
    explicit = config.get("_explicit", None)
    def tag(*keys):
        # If any of the canonical keys for a grouped option is explicit
        # (e.g. user wrote `cutoff 6 4`, which sets cutoff_radial AND
        # cutoff_angular), mark the whole row as (input).
        if explicit is None:
            return "(input)  "
        return "(input)  " if any(k in explicit for k in keys) else "(default)"

    lines = []
    lines.append("Model architecture")
    lines.append("------------------")
    lines.append(f"  {tag('type_names', 'num_types'):10}  types        "
                 f"{config['num_types']}  {' '.join(config['type_names'])}")
    lines.append(f"  {tag('cutoff_radial', 'cutoff_angular'):10}  cutoff       "
                 f"{config['cutoff_radial']} {config['cutoff_angular']}")
    lines.append(f"  {tag('n_max_radial', 'n_max_angular'):10}  n_max        "
                 f"{config['n_max_radial']} {config['n_max_angular']}")
    lines.append(f"  {tag('basis_size_radial', 'basis_size_angular'):10}  "
                 f"basis_size   "
                 f"{config['basis_size_radial']} {config['basis_size_angular']}")
    lm_pad = (config['l_max'] + [0] * 7)[:7]
    lines.append(f"  {tag('l_max'):10}  l_max        "
                 f"{' '.join(str(x) for x in lm_pad)}\n"
                 f"  {'':10}  (L_3b, q_222, q_1111, q_112, q_123, q_233, q_134)")
    lines.append(f"  {tag('neuron'):10}  neuron       {config['neuron']}")
    if config.get("zbl") is not None:
        zbl_extra = ""
        if config.get("typewise_cutoff_zbl_factor") is not None:
            zbl_extra = f"  typewise factor {config['typewise_cutoff_zbl_factor']}"
        lines.append(f"  {tag('zbl'):10}  zbl          {config['zbl']}{zbl_extra}")
    if config.get("spin_mode", 0):
        mode = 1
        family = "GPUMD c516 tensor descriptor"
        lines.append(
            f"  {tag('spin_version'):10}  spin_version {mode} ({family})"
        )
        lines.append(f"  {tag('spin_n_max'):10}  spin_n_max "
                     f"{config['spin_n_max']}")
        lines.append(f"  {tag('spin_basis_size'):10}  spin_basis_size "
                     f"{config['spin_basis_size'][0]}")
        lines.append(f"  {tag('spin_l_max'):10}  spin_l_max  "
                     f"{config['spin_l_max'][0]}")
        lines.append(f"  {tag('spin_order'):10}  spin_order  "
                     f"{config['spin_order']}")
        lines.append(f"  {tag('spin_soc'):10}  spin_soc     "
                     f"{config['spin_soc']}")
        spin_cutoffs = config.get(
            "spin_cutoff_by_type", [config["spin_cutoff"][0]]
        )
        if all(value == spin_cutoffs[0] for value in spin_cutoffs[1:]):
            spin_cutoffs = spin_cutoffs[:1]
        spin_cutoff_text = " ".join(str(value) for value in spin_cutoffs)
        lines.append(f"  {tag('spin_cutoff'):10}  spin_cutoff "
                     f"{spin_cutoff_text}")
        if "spin_wall" in config:
            values = " ".join(map(str, config["spin_wall"]))
            lines.append(f"  {tag('spin_wall'):10}  spin_wall {values}")

    lines.append("")
    lines.append("Training schedule (Stage 1)")
    lines.append("---------------------------")
    lines.append(f"  {tag('num_epochs'):10}  epoch        {config['num_epochs']}")
    lines.append(f"  {tag('batch_size'):10}  batch        {config['batch_size']}")
    lines.append(f"  {tag('eval_batch_size'):10}  eval_batch   "
                 f"{config['eval_batch_size']}")
    lines.append(f"  {tag('lr'):10}  lr           {config['lr']}")
    lines.append(f"  {tag('stop_lr'):10}  stop_lr      {config['stop_lr']}")
    lines.append(f"  {tag('lr_scheduler'):10}  lr_scheduler {config['lr_scheduler']}")
    # `scheduler_patience` serves both modes: for plateau it is the number
    # of non-improving epochs before LR reduction; for step it is the LR
    # step interval (StepLR's `step_size`).
    patience_label = ("step_size" if config['lr_scheduler'] == 'step'
                      else "patience")
    lines.append(f"  {tag('scheduler_patience'):10}  {patience_label:11}  "
                 f"{config['scheduler_patience']}")
    lines.append(f"  {tag('scheduler_factor'):10}  factor       "
                 f"{config['scheduler_factor']}")
    lines.append(f"  {tag('max_grad_norm'):10}  max_grad     {config['max_grad_norm']}")
    lines.append(f"  {tag('lambda_e'):10}  lambda_e     {config['lambda_e']}")
    lines.append(f"  {tag('lambda_f'):10}  lambda_f     {config['lambda_f']}")
    lines.append(f"  {tag('lambda_v'):10}  lambda_v     {config['lambda_v']}")
    if config.get("spin_mode", 0):
        lines.append(f"  {tag('lambda_m'):10}  lambda_m     "
                     f"{config['lambda_m']}")
        lines.append(f"  {tag('lambda_tau'):10}  lambda_tau   "
                     f"{config['lambda_tau']}")
    if config.get("weight_decay", 0.0):
        lines.append(f"  {tag('weight_decay'):10}  weight_decay "
                     f"{config['weight_decay']}")
    if config.get("weight_decay_soc", 0.0):
        lines.append(f"  {tag('weight_decay_soc'):10}  weight_decay_soc "
                     f"{config['weight_decay_soc']}")
    if config.get("soc_init_scale", 1.0) < 1.0:
        lines.append(f"  {tag('soc_init_scale'):10}  soc_init_scale "
                     f"{config['soc_init_scale']}")
    if config.get("soc_qscaler_cap", False):
        lines.append(f"  {tag('soc_qscaler_cap'):10}  soc_qscaler_cap 1")
    if config.get("lambda_soc_rotation", 0.0) > 0.0:
        lines.append(f"  {tag('lambda_soc_rotation'):10}  lambda_soc_rotation "
                     f"{config['lambda_soc_rotation']}")
        lines.append(f"  {tag('soc_deadzone_mev'):10}  soc_deadzone_mev "
                     f"{config['soc_deadzone_mev']}")
        lines.append(f"  {tag('soc_rotation_file'):10}  soc_rotation_file "
                     f"{config['soc_rotation_file']}")
        lines.append(f"  {tag('soc_rotation_every'):10}  soc_rotation_every "
                     f"{config.get('soc_rotation_every', 1)}")
    if config.get("stage2"):
        lines.append("")
        lines.append("Training schedule (Stage 2)")
        lines.append("---------------------------")
        ss = config.get("start_stage2")
        ss_str = f"{ss}" if ss is not None else f"auto (0.5 * {config['num_epochs']})"
        lines.append(f"  {tag('start_stage2'):10}  start_stage2 {ss_str}")
        lines.append(f"  {tag('stage2_lr'):10}  stage2_lr    {config['stage2_lr']}")
        # The stage 2 scheduler can override stage 1's patience / factor.
        # Fall back to the stage 1 values when not explicitly set.
        s2p = config.get('stage2_scheduler_patience', config['scheduler_patience'])
        s2f = config.get('stage2_scheduler_factor',   config['scheduler_factor'])
        lines.append(f"  {tag('stage2_scheduler_patience'):10}  "
                     f"stage2_scheduler_patience {s2p}")
        lines.append(f"  {tag('stage2_scheduler_factor'):10}  "
                     f"stage2_scheduler_factor   {s2f}")
        lines.append(f"  {tag('stage2_pref_e'):10}  stage2_lambda_e {config['stage2_pref_e']}")
        lines.append(f"  {tag('stage2_pref_f'):10}  stage2_lambda_f {config['stage2_pref_f']}")
        lines.append(f"  {tag('stage2_pref_v'):10}  stage2_lambda_v {config['stage2_pref_v']}")
        if config.get("spin_mode", 0):
            lines.append(f"  {tag('stage2_pref_m'):10}  stage2_lambda_m "
                         f"{config['stage2_pref_m']}")
            lines.append(f"  {tag('stage2_pref_tau'):10}  "
                         f"stage2_lambda_tau {config['stage2_pref_tau']}")

    return lines


def resolve_training_spin_walls(config, frames, log, *, reduce_device=None, signature=None):
    saved = None
    if signature is not None and config["spin_mode"]:
        if (signature.get("type_names") != config["type_names"]
                or not isinstance(signature.get("spin"), dict)):
            raise ValueError("checkpoint architecture does not match the current config")
        saved = signature["spin"].get("spin_wall", [0.0] * (4 * config["num_types"]))
    resolved = resolve_spin_walls(config, frames, reduce_device=reduce_device, saved=saved)
    if resolved is not config:
        values = " ".join(f"{v:.17g}" for v in resolved["spin_wall"])
        log(f"  resolved spin_wall: {values}")
    return resolved


# ---------------------------------------------------------------------------
# Data store — host-resident, batches streamed to the device
# ---------------------------------------------------------------------------

class StreamDataStore:
    """The training data store: host-resident, GPU memory scales with batch
    size only.

    Every per-structure array stays in host memory. ``collate(indices)``
    assembles the requested frames on the CPU, copies just that batch to the
    device (via a pinned staging copy so the H2D transfer is async), and
    computes the Chebyshev/angular basis for the batch on the fly. The
    background-prefetch iteration in ``iter_collated`` plus the pinned async
    copies hide the streaming work behind the device compute — benchmarks
    across 1-16 element types showed speed parity with a fully preloaded
    GPU store (which this class replaced) at ~10-15x less GPU memory, so
    streaming is the only data path.

    The per-batch basis is chunking-invariant per-pair elementwise math, so
    every batch is bit-identical no matter how the dataset is batched.
    """

    def __init__(self, structures: List[Dict], device: torch.device,
                 dtype: torch.dtype, config: dict = None):
        if config is None:
            raise ValueError("StreamDataStore requires config (it computes "
                             "the cached basis per batch)")
        self.device = device
        self.dtype = dtype
        self.n = len(structures)
        self.has_cached_basis = True
        self.has_spin = bool(config.get("spin_mode", 0))
        if self.has_spin and any("spins" not in s for s in structures):
            raise ValueError(
                "model nep_spin requires a spin/moment vector for every atom")
        self._pin = device.type == "cuda"

        # Basis parameters (needed at collate time).
        self._rc_r = config["cutoff_radial"]
        self._rc_a = config["cutoff_angular"]
        self._bs_r = config["basis_size_radial"]
        self._bs_a = config["basis_size_angular"]
        self._l3 = config["l_max"][0]
        self._num_lm = (sum(2 * ll + 1 for ll in range(1, self._l3 + 1))
                        if self._l3 >= 1 else 0)
        self._basis_fn = self._basis_impl  # swapped by compile_basis()

        self.natoms = [int(s["natoms"]) for s in structures]
        self.contrast_specs = ([s.get("contrast_spec") for s in structures]
                               if any("contrast_spec" in s for s in structures) else None)
        # Normal small-cell lists are center ordered; external or image-major lists may be unsorted.
        self.ordered_centers = self.has_spin and device.type == "cuda" and all(
            np.all(frame[key][1:] >= frame[key][:-1])
            for frame in structures for key in ("pair_i_spin", "pair_i_ang", "pair_i_rad"))
        self._nat = np.asarray(self.natoms, dtype=np.int64)
        self._nrad = np.asarray([len(s["pair_i_rad"]) for s in structures],
                                dtype=np.int64)
        self._nang = np.asarray([len(s["pair_i_ang"]) for s in structures],
                                dtype=np.int64)
        self._nspin = (np.asarray(
            [len(s["pair_i_spin"]) for s in structures], dtype=np.int64)
            if self.has_spin else None)
        self._nat_cum = np.concatenate([[0], np.cumsum(self._nat)])
        self._nrad_cum = np.concatenate([[0], np.cumsum(self._nrad)])
        self._nang_cum = np.concatenate([[0], np.cumsum(self._nang)])
        self._nspin_cum = (np.concatenate([[0], np.cumsum(self._nspin)])
                           if self.has_spin else None)
        self.type_counts = [
            np.bincount(s["atom_types"], minlength=len(config["type_names"]))
            for s in structures
        ]

        # One concatenated CPU tensor per field (frame order); collate
        # slices them via the cumulative offsets above.
        self._at_all = torch.from_numpy(
            np.concatenate([s["atom_types"] for s in structures]))
        self._pi_r_all = torch.from_numpy(
            np.concatenate([s["pair_i_rad"] for s in structures]))
        self._pj_r_all = torch.from_numpy(
            np.concatenate([s["pair_j_rad"] for s in structures]))
        self._rij_r_all = torch.from_numpy(
            np.concatenate([s["rij_rad"] for s in structures])).to(dtype)
        self._pi_a_all = torch.from_numpy(
            np.concatenate([s["pair_i_ang"] for s in structures]))
        self._pj_a_all = torch.from_numpy(
            np.concatenate([s["pair_j_ang"] for s in structures]))
        self._rij_a_all = torch.from_numpy(
            np.concatenate([s["rij_ang"] for s in structures])).to(dtype)
        if self.has_spin:
            self._pi_s_all = torch.from_numpy(
                np.concatenate([s["pair_i_spin"] for s in structures]))
            self._pj_s_all = torch.from_numpy(
                np.concatenate([s["pair_j_spin"] for s in structures]))
            self._rij_s_all = torch.from_numpy(
                np.concatenate([s["rij_spin"] for s in structures])).to(dtype)

        # Cached and externally preprocessed structures can have independent edge orders.
        self._same_spin_edges = self.has_spin and np.array_equal(self._nrad, self._nspin) and all(
            torch.equal(radial, spin) for radial, spin in (
                (self._pi_r_all, self._pi_s_all), (self._pj_r_all, self._pj_s_all),
                (self._rij_r_all, self._rij_s_all)))

        self.energy = [float(s["energy"]) if "energy" in s else 0.0
                       for s in structures]
        self.has_energy_flag = ["energy" in s for s in structures]
        self.has_forces_flag = ["forces" in s for s in structures]
        self.has_virial_flag = ["virial" in s for s in structures]
        self.has_spins_flag = [
            self.has_spin and "spins" in s for s in structures]
        self.has_mforces_flag = [
            self.has_spin and "mforces" in s for s in structures]
        self.has_tau_flag = [
            self.has_spin and "tau" in s for s in structures]
        batch_groups = [s.get("response_batch_group", s.get("response_group")) for s in structures]
        response_names = sorted({str(key) for key in batch_groups if key is not None})
        response_index = {name: i for i, name in enumerate(response_names)}
        self.response_group_ids = [response_index.get(str(key), -1) for key in batch_groups]

        np_dtype = np.float32 if dtype == torch.float32 else np.float64
        f_parts = []
        for s in structures:
            if "forces" in s:
                f_parts.append(np.asarray(s["forces"]).reshape(-1, 3))
            else:
                f_parts.append(np.zeros((s["natoms"], 3), dtype=np_dtype))
        self._f_all = torch.from_numpy(
            np.concatenate(f_parts).astype(np_dtype, copy=False))

        if self.has_spin:
            spin_parts = []
            mforce_parts = []
            tau_parts = []
            tangent_parts = []
            for s in structures:
                natoms = s["natoms"]
                spin_parts.append(np.asarray(
                    s.get("spins", np.zeros((natoms, 3)))).reshape(-1, 3))
                mforce_parts.append(np.asarray(
                    s.get("mforces", np.zeros((natoms, 3)))).reshape(-1, 3))
                tau_parts.append(np.asarray(
                    s.get("tau", np.zeros((natoms, 3)))).reshape(-1, 3))
                tangent_parts.append(np.asarray(
                    s.get("spin_tangent", np.zeros((natoms, 3)))
                ).reshape(-1, 3))
            np_dtype = np.float32 if dtype == torch.float32 else np.float64
            self._spins_all = torch.from_numpy(
                np.concatenate(spin_parts).astype(np_dtype, copy=False))
            self._mforces_all = torch.from_numpy(
                np.concatenate(mforce_parts).astype(np_dtype, copy=False))
            self._tau_all = torch.from_numpy(
                np.concatenate(tau_parts).astype(np_dtype, copy=False))
            self._tangent_all = torch.from_numpy(
                np.concatenate(tangent_parts).astype(np_dtype, copy=False))

        v_parts = []
        for s in structures:
            if "virial" in s:
                v = np.asarray(s["virial"]).reshape(-1)
                if v.shape[0] == 6:
                    v_parts.append(np.array([v[0], v[3], v[5],
                                             v[3], v[1], v[4],
                                             v[5], v[4], v[2]]))
                else:
                    v_parts.append(v[:9])
            else:
                v_parts.append(np.zeros(9))
        self._v_all = torch.from_numpy(
            np.stack(v_parts).astype(np_dtype, copy=False))

        # Per-frame CPU views — predict_from_store reads
        # ``data_store.forces[i].cpu()`` / ``.virial[i].cpu()`` (no-ops on
        # these CPU views).
        self.forces = list(torch.split(self._f_all, self.natoms))
        self.virial = list(torch.unbind(self._v_all, dim=0))

        # Device copy is kept for predict_from_store (which calls .cpu() on
        # it); collate gathers from the CPU copy and ships the gathered
        # slice through the same pinned/async channel as every other field —
        # indexing the device copy with a pageable index tensor would force
        # a full compute-stream drain per batch (a hidden ~5-10 ms/step
        # sync, the single largest pipeline stall found by profiling).
        vol_cat = np.asarray([s.get("volume", 0.0) for s in structures],
                             dtype=np_dtype)
        self._vol_cpu = torch.from_numpy(vol_cat).to(dtype)
        self.volumes = self._vol_cpu.to(device=device)

        self._e_flag_t = torch.tensor(self.has_energy_flag, dtype=torch.bool)
        self._f_flag_t = torch.tensor(self.has_forces_flag, dtype=torch.bool)
        self._v_flag_t = torch.tensor(self.has_virial_flag, dtype=torch.bool)
        self._energy_t = torch.tensor(self.energy, dtype=dtype)
        self._energy_residual_t = None
        self.energy_weights = np.asarray([
            s.get("energy_weight", 1.0) if has_energy else 0.0
            for s, has_energy in zip(structures, self.has_energy_flag)
        ], dtype=np.float64)
        self._energy_weight_t = torch.as_tensor(self.energy_weights, dtype=dtype)
        self._energy_loss_weight_t = torch.as_tensor([
            weight * s.get("weight", 1.0)**2
            for s, weight in zip(structures, self.energy_weights)
        ], dtype=dtype)
        self._nat_t = torch.from_numpy(self._nat)
        if self.has_spin:
            self._m_flag_t = torch.tensor(
                self.has_mforces_flag, dtype=torch.bool)
            self._tau_flag_t = torch.tensor(self.has_tau_flag, dtype=torch.bool)
            self._response_group_t = torch.tensor(
                self.response_group_ids, dtype=torch.long)
            self.spins = list(torch.split(self._spins_all, self.natoms))
            self.mforces = list(torch.split(self._mforces_all, self.natoms))
            self.tau = list(torch.split(self._tau_all, self.natoms))

        self.n_energy = sum(self.has_energy_flag)
        self.n_forces = sum(self.has_forces_flag)
        self.n_virial = sum(self.has_virial_flag)
        self.n_mforces = sum(self.has_mforces_flag)
        self.n_tau = sum(self.has_tau_flag)
        self.has_forces = self.n_forces > 0
        self.has_virial = self.n_virial > 0
        self.has_mforces = self.n_mforces > 0
        self.has_tau = self.n_tau > 0
        self._e_flag_np = np.asarray(self.has_energy_flag, dtype=bool)
        self._f_flag_np = np.asarray(self.has_forces_flag, dtype=bool)
        self._v_flag_np = np.asarray(self.has_virial_flag, dtype=bool)
        self._m_flag_np = np.asarray(self.has_mforces_flag, dtype=bool) if self.has_spin else None
        self._tau_flag_np = np.asarray(self.has_tau_flag, dtype=bool) if self.has_spin else None
        self._gpu_resident = False
        self._gpu_er = None
        self._eval_graph_cache = {}
        self._init_gpu_resident()

    def _init_gpu_resident(self):
        """Keep the shard resident on GPU when it comfortably fits in VRAM.

        Eliminates CPU collate, pinned staging allocations, and PCIe H2D traffic
        via a 3-kernel GPU gather directly into exact or static graph buffers.
        """
        mode = os.environ.get("TORCHNEP_GPU_RESIDENT", "auto").strip().lower()
        if mode in ("0", "false", "no", "off"):
            return
        if (self.device.type != "cuda" or torch.version.hip is not None
                or self.contrast_specs is not None or self.n == 0):
            return
        if int(self._nat.max()) >= 2**31 - 1:
            return
        from . import spin_ops
        if spin_ops._extension() is None:
            return
        # Estimate resident footprint (pair indices stored as int32).
        est = (
            self._at_all.numel() * 8
            + self._f_all.numel() * self._f_all.element_size()
            + self._v_all.numel() * self._v_all.element_size()
            + self._rij_r_all.numel() * self._rij_r_all.element_size()
            + self._rij_a_all.numel() * self._rij_a_all.element_size()
            + (self._pi_r_all.numel() + self._pj_r_all.numel()
               + self._pi_a_all.numel() + self._pj_a_all.numel()) * 4
        )
        if self.has_spin:
            est += (self._spins_all.numel() * 4) * self._spins_all.element_size()
            if not self._same_spin_edges:
                est += (self._rij_s_all.numel() * self._rij_s_all.element_size()
                        + (self._pi_s_all.numel() + self._pj_s_all.numel()) * 4)
        try:
            free_bytes, _ = torch.cuda.mem_get_info(self.device)
        except Exception:
            return
        cap_frac = 0.75 if mode in ("1", "true", "yes", "on") else 0.45
        if est > int(free_bytes * cap_frac):
            return
        dev = self.device
        dt = self.dtype
        try:
            self._gpu_nat_cum = torch.from_numpy(self._nat_cum).to(dev)
            self._gpu_nrad_cum = torch.from_numpy(self._nrad_cum).to(dev)
            self._gpu_nang_cum = torch.from_numpy(self._nang_cum).to(dev)
            self._gpu_e = self._energy_t.to(dev)
            self._gpu_na = self._nat_t.to(dtype=dt, device=dev)
            self._gpu_em = self._e_flag_t.to(dev)
            self._gpu_ew = self._energy_weight_t.to(dev)
            self._gpu_elw = self._energy_loss_weight_t.to(dev)
            self._gpu_v = self._v_all.to(dtype=dt, device=dev)
            self._gpu_vm = self._v_flag_t.to(dev)
            self._gpu_vol = self._vol_cpu.to(dev)
            self._gpu_at = self._at_all.to(dev)
            self._gpu_f = self._f_all.to(dev)
            self._gpu_fflag = self._f_flag_t.to(dev)
            self._gpu_pi_r = self._pi_r_all.to(dtype=torch.int32, device=dev)
            self._gpu_pj_r = self._pj_r_all.to(dtype=torch.int32, device=dev)
            self._gpu_rij_r = self._rij_r_all.to(dev)
            self._gpu_pi_a = self._pi_a_all.to(dtype=torch.int32, device=dev)
            self._gpu_pj_a = self._pj_a_all.to(dtype=torch.int32, device=dev)
            self._gpu_rij_a = self._rij_a_all.to(dev)
            self._empty_f = torch.empty(0, dtype=dt, device=dev)
            self._empty_b = torch.empty(0, dtype=torch.bool, device=dev)
            self._empty_i64 = torch.empty(0, dtype=torch.int64, device=dev)
            self._empty_i32 = torch.empty(0, dtype=torch.int32, device=dev)
            if self.has_spin:
                self._gpu_rg = self._response_group_t.to(dev)
                self._gpu_sp = self._spins_all.to(dev)
                self._gpu_mf = self._mforces_all.to(dev)
                self._gpu_mflag = self._m_flag_t.to(dev)
                self._gpu_tau = self._tau_all.to(dev)
                self._gpu_tflag = self._tau_flag_t.to(dev)
                self._gpu_tan = self._tangent_all.to(dev)
                if self._same_spin_edges:
                    self._gpu_nspin_cum = self._gpu_nrad_cum
                    self._gpu_pi_s = self._gpu_pi_r
                    self._gpu_pj_s = self._gpu_pj_r
                    self._gpu_rij_s = self._gpu_rij_r
                else:
                    self._gpu_nspin_cum = torch.from_numpy(self._nspin_cum).to(dev)
                    self._gpu_pi_s = self._pi_s_all.to(dtype=torch.int32, device=dev)
                    self._gpu_pj_s = self._pj_s_all.to(dtype=torch.int32, device=dev)
                    self._gpu_rij_s = self._rij_s_all.to(dev)
            else:
                self._gpu_nspin_cum = self._empty_i64
                self._gpu_rg = self._empty_i64
                self._gpu_sp = self._empty_f
                self._gpu_mf = self._empty_f
                self._gpu_mflag = self._empty_b
                self._gpu_tau = self._empty_f
                self._gpu_tflag = self._empty_b
                self._gpu_tan = self._empty_f
                self._gpu_pi_s = self._empty_i32
                self._gpu_pj_s = self._empty_i32
                self._gpu_rij_s = self._empty_f
            # 8-slot pinned ring buffer for tiny per-batch frame/offset metadata (~3 KB).
            self._meta_cap = 0
            self._meta_hosts = None
            self._meta_events = [torch.cuda.Event() for _ in range(8)]
            self._meta_slot = 0
            self._meta_dev = None
            self._gpu_resident = True
        except torch.cuda.OutOfMemoryError:
            for attr in list(self.__dict__.keys()):
                if attr.startswith("_gpu_"):
                    delattr(self, attr)
            self._gpu_resident = False
            self._gpu_er = None

    def _ensure_meta_ring(self, meta_len: int):
        if meta_len > self._meta_cap:
            cap = max(meta_len, 4096)
            self._meta_hosts = [
                torch.empty(cap, dtype=torch.int64, pin_memory=True)
                for _ in range(8)
            ]
            self._meta_dev = torch.empty(cap, dtype=torch.int64, device=self.device)
            self._meta_events = [torch.cuda.Event() for _ in range(8)]
            self._meta_slot = 0
            self._meta_cap = cap

    def gather_gpu_batch(self, indices: List[int], *, target_static=None,
                         radii=None, shared_spin_edges: bool = False):
        """Assemble a batch directly on GPU via gpu_gather_batch."""
        from . import spin_ops
        idx = np.asarray(indices, dtype=np.int64)
        B = int(idx.shape[0])
        nat = self._nat[idx]
        nr = self._nrad[idx]
        na = self._nang[idx]
        # The graph may use distinct padding radii even for identical real edges.
        use_shared_spin = self.has_spin and (
            shared_spin_edges if target_static is not None else self._same_spin_edges)

        atom_off = np.empty(B + 1, dtype=np.int64)
        atom_off[0] = 0
        np.cumsum(nat, out=atom_off[1:])
        rad_off = np.empty(B + 1, dtype=np.int64)
        rad_off[0] = 0
        np.cumsum(nr, out=rad_off[1:])
        ang_off = np.empty(B + 1, dtype=np.int64)
        ang_off[0] = 0
        np.cumsum(na, out=ang_off[1:])

        N_real = int(atom_off[B])
        Er_real = int(rad_off[B])
        Ea_real = int(ang_off[B])

        if self.has_spin and not use_shared_spin:
            ns = self._nspin[idx]
            spin_off = np.empty(B + 1, dtype=np.int64)
            spin_off[0] = 0
            np.cumsum(ns, out=spin_off[1:])
            Es_real = int(spin_off[B])
            meta_len = 5 * B + 4
        else:
            spin_off = None
            Es_real = Er_real if self.has_spin else 0
            meta_len = 4 * B + 3

        self._ensure_meta_ring(meta_len)
        slot = self._meta_slot
        self._meta_slot = (slot + 1) & 7
        self._meta_events[slot].synchronize()
        host_buf = self._meta_hosts[slot]
        host_np = host_buf.numpy()
        p = 0
        host_np[p:p + B] = idx; p += B
        host_np[p:p + B + 1] = atom_off; p += B + 1
        host_np[p:p + B + 1] = rad_off; p += B + 1
        host_np[p:p + B + 1] = ang_off; p += B + 1
        if spin_off is not None:
            host_np[p:p + B + 1] = spin_off; p += B + 1

        dev_meta = self._meta_dev[:meta_len]
        dev_meta.copy_(host_buf[:meta_len], non_blocking=True)
        self._meta_events[slot].record()

        q = 0
        t_ids = dev_meta[q:q + B]; q += B
        t_aoff = dev_meta[q:q + B + 1]; q += B + 1
        t_roff = dev_meta[q:q + B + 1]; q += B + 1
        t_xoff = dev_meta[q:q + B + 1]; q += B + 1
        t_soff = dev_meta[q:q + B + 1] if spin_off is not None else t_roff

        has_er = self._gpu_er is not None
        dev = self.device
        dt = self.dtype

        if target_static is not None:
            dst = target_static
            rc_r = float(radii["rad"]) if radii else float(self._rc_r)
            rc_a = float(radii["ang"]) if radii else float(self._rc_a)
            rc_s = float(radii["spin"]) if radii else float(self._rc_r)
        else:
            dst = {
                "N": N_real, "num_structures": B,
                "has_e": bool(self._e_flag_np[idx].any()),
                "has_f": bool(self._f_flag_np[idx].any()),
                "has_v": bool(self._v_flag_np[idx].any()),
                "atom_types": torch.empty(N_real, dtype=torch.int64, device=dev),
                "struct_idx": torch.empty(N_real, dtype=torch.int64, device=dev),
                "pair_i_rad": torch.empty(Er_real, dtype=torch.int64, device=dev),
                "pair_j_rad": torch.empty(Er_real, dtype=torch.int64, device=dev),
                "rij_rad": torch.empty((Er_real, 3), dtype=dt, device=dev),
                "pair_i_ang": torch.empty(Ea_real, dtype=torch.int64, device=dev),
                "pair_j_ang": torch.empty(Ea_real, dtype=torch.int64, device=dev),
                "rij_ang": torch.empty((Ea_real, 3), dtype=dt, device=dev),
                "energy": torch.empty(B, dtype=dt, device=dev),
                "natoms": torch.empty(B, dtype=dt, device=dev),
                "energy_mask": torch.empty(B, dtype=torch.bool, device=dev),
                "energy_weight": torch.empty(B, dtype=dt, device=dev),
                "energy_loss_weight": torch.empty(B, dtype=dt, device=dev),
                "forces": torch.empty((N_real, 3), dtype=dt, device=dev),
                "force_mask": torch.empty(N_real, dtype=torch.bool, device=dev),
                "virial": torch.empty((B, 9), dtype=dt, device=dev),
                "virial_mask": torch.empty(B, dtype=torch.bool, device=dev),
                "volumes": torch.empty(B, dtype=dt, device=dev),
            }
            if has_er:
                dst["energy_residual"] = torch.empty(B, dtype=dt, device=dev)
            if self.has_spin:
                dst["has_m"] = bool(self._m_flag_np[idx].any())
                dst["has_tau"] = bool(self._tau_flag_np[idx].any())
                dst["spins"] = torch.empty((N_real, 3), dtype=dt, device=dev)
                dst["spin_tangent"] = torch.empty((N_real, 3), dtype=dt, device=dev)
                dst["mforces"] = torch.empty((N_real, 3), dtype=dt, device=dev)
                dst["mforce_mask"] = torch.empty(N_real, dtype=torch.bool, device=dev)
                dst["tau"] = torch.empty((N_real, 3), dtype=dt, device=dev)
                dst["tau_mask"] = torch.empty(N_real, dtype=torch.bool, device=dev)
                dst["response_group_ids"] = torch.empty(B, dtype=torch.int64, device=dev)
                if use_shared_spin:
                    dst["pair_i_spin"] = dst["pair_i_rad"]
                    dst["pair_j_spin"] = dst["pair_j_rad"]
                    dst["rij_spin"] = dst["rij_rad"]
                else:
                    dst["pair_i_spin"] = torch.empty(Es_real, dtype=torch.int64, device=dev)
                    dst["pair_j_spin"] = torch.empty(Es_real, dtype=torch.int64, device=dev)
                    dst["rij_spin"] = torch.empty((Es_real, 3), dtype=dt, device=dev)
            rc_r, rc_a, rc_s = float(self._rc_r), float(self._rc_a), float(self._rc_r)

        spin_ops._extension().gpu_gather_batch(
            t_ids, t_aoff, t_roff, t_xoff, t_soff,
            N_real, Er_real, Ea_real, Es_real,
            rc_r, rc_a, rc_s,
            self.has_spin, use_shared_spin, has_er,
            self._gpu_nat_cum, self._gpu_nrad_cum, self._gpu_nang_cum, self._gpu_nspin_cum,
            self._gpu_e, self._gpu_er if has_er else self._empty_f,
            self._gpu_na, self._gpu_em, self._gpu_ew, self._gpu_elw,
            self._gpu_v, self._gpu_vm, self._gpu_vol, self._gpu_rg,
            self._gpu_at, self._gpu_f, self._gpu_fflag,
            self._gpu_sp, self._gpu_mf, self._gpu_mflag,
            self._gpu_tau, self._gpu_tflag, self._gpu_tan,
            self._gpu_pi_r, self._gpu_pj_r, self._gpu_rij_r,
            self._gpu_pi_a, self._gpu_pj_a, self._gpu_rij_a,
            self._gpu_pi_s, self._gpu_pj_s, self._gpu_rij_s,
            dst["energy"], dst["energy_residual"] if has_er else self._empty_f,
            dst["natoms"], dst["energy_mask"], dst["energy_weight"], dst["energy_loss_weight"],
            dst["virial"], dst["virial_mask"], dst["volumes"],
            dst["response_group_ids"] if self.has_spin else self._empty_i64,
            dst["atom_types"], dst["struct_idx"], dst["forces"], dst["force_mask"],
            dst["spins"] if self.has_spin else self._empty_f,
            dst["mforces"] if self.has_spin else self._empty_f,
            dst["mforce_mask"] if self.has_spin else self._empty_b,
            dst["tau"] if self.has_spin else self._empty_f,
            dst["tau_mask"] if self.has_spin else self._empty_b,
            dst["spin_tangent"] if self.has_spin else self._empty_f,
            dst["pair_i_rad"], dst["pair_j_rad"], dst["rij_rad"],
            dst["pair_i_ang"], dst["pair_j_ang"], dst["rij_ang"],
            dst["pair_i_spin"] if (self.has_spin and not use_shared_spin) else self._empty_i64,
            dst["pair_j_spin"] if (self.has_spin and not use_shared_spin) else self._empty_i64,
            dst["rij_spin"] if (self.has_spin and not use_shared_spin) else self._empty_f,
        )
        if target_static is None:
            (dst["fk_rad"], dst["fkp_rad"], dst["d12inv_rad"],
             dst["fk_ang"], dst["fkp_ang"], dst["d12inv_ang"],
             dst["blm"]) = self._basis_fn(dst["rij_rad"], dst["rij_ang"])
            return dst
        return None

    def _cat(self, t, indices, cum):
        """Concatenate the per-frame slices of ``t`` for ``indices`` (CPU)."""
        return torch.cat([t[cum[i]:cum[i + 1]] for i in indices])

    def _to_dev(self, t):
        """Host -> device via pinned staging (async under the CUDA caching
        host allocator, which defers reuse of the staging block until the
        copy's recorded event completes)."""
        if self._pin:
            return t.pin_memory().to(self.device, non_blocking=True)
        return t.to(self.device)

    def _assemble_cpu(self, indices: List[int], layout=None) -> Dict:
        """CPU half of collate: gather the frames' arrays into contiguous
        (pinned) host tensors. Runs entirely on the CPU, so a background
        thread can execute it while the device chews the previous batch
        (see ``iter_collated``)."""
        idx = np.asarray(indices, dtype=np.int64)
        nat = self._nat[idx]
        nr = self._nrad[idx]
        na = self._nang[idx]
        offsets = np.concatenate([[0], np.cumsum(nat)])

        idx_t = torch.from_numpy(idx)
        nat_t = torch.from_numpy(nat)
        nr_t = torch.from_numpy(nr)
        na_t = torch.from_numpy(na)
        off_t = torch.from_numpy(offsets[:-1])

        # Pair indices are frame-local in storage; shift each frame's pairs
        # by its atom offset within the batch.
        off_rep_r = torch.repeat_interleave(off_t, nr_t)
        off_rep_a = torch.repeat_interleave(off_t, na_t)
        shared_edges = layout is not None and layout.shared_edges
        if self.has_spin and not shared_edges:
            ns = self._nspin[idx]
            ns_t = torch.from_numpy(ns)
            off_rep_s = torch.repeat_interleave(off_t, ns_t)

        pin = self._pin and layout is None
        def _stage(t):
            return t.pin_memory() if pin else t

        out = {
            "N": int(offsets[-1]), "num_structures": len(indices),
            "idx_t": idx_t,
            "atom_types": _stage(self._cat(self._at_all, idx, self._nat_cum)),
            "struct_idx": _stage(torch.repeat_interleave(
                torch.arange(len(indices), dtype=torch.long), nat_t)),
            "pair_i_rad": _stage(
                self._cat(self._pi_r_all, idx, self._nrad_cum) + off_rep_r),
            "pair_j_rad": _stage(
                self._cat(self._pj_r_all, idx, self._nrad_cum) + off_rep_r),
            "rij_rad": _stage(self._cat(self._rij_r_all, idx, self._nrad_cum)),
            "pair_i_ang": _stage(
                self._cat(self._pi_a_all, idx, self._nang_cum) + off_rep_a),
            "pair_j_ang": _stage(
                self._cat(self._pj_a_all, idx, self._nang_cum) + off_rep_a),
            "rij_ang": _stage(self._cat(self._rij_a_all, idx, self._nang_cum)),
            "energy": _stage(self._energy_t[idx_t]),
            "natoms": _stage(self._nat_t[idx_t].to(self.dtype)),
            "energy_mask": _stage(self._e_flag_t[idx_t]),
            "energy_weight": _stage(self._energy_weight_t[idx_t]),
            "energy_loss_weight": _stage(self._energy_loss_weight_t[idx_t]),
            "forces": _stage(self._cat(self._f_all, idx, self._nat_cum)),
            "force_mask": _stage(torch.repeat_interleave(
                self._f_flag_t[idx_t], nat_t)),
            "virial": _stage(self._v_all[idx_t].to(self.dtype)),
            "virial_mask": _stage(self._v_flag_t[idx_t]),
            "volumes": _stage(self._vol_cpu[idx_t]),
            # CPU-side mask summaries: the training loop branches on
            # "does this batch have any energy/force/virial labels" — as
            # host bools they cost nothing, while `mask.any()` on the
            # device tensor would drain the compute stream every step.
            "has_e": bool(self._e_flag_t[idx_t].any()),
            "has_f": bool(self._f_flag_t[idx_t].any()),
            "has_v": bool(self._v_flag_t[idx_t].any()),
        }
        if self.has_spin:
            if not shared_edges:
                out.update({
                    "pair_i_spin": _stage(
                        self._cat(self._pi_s_all, idx, self._nspin_cum)
                        + off_rep_s),
                    "pair_j_spin": _stage(
                        self._cat(self._pj_s_all, idx, self._nspin_cum)
                        + off_rep_s),
                    "rij_spin": _stage(
                        self._cat(self._rij_s_all, idx, self._nspin_cum)),
                })
            out.update({
                "spins": _stage(self._cat(
                    self._spins_all, idx, self._nat_cum)),
                "spin_tangent": _stage(self._cat(
                    self._tangent_all, idx, self._nat_cum)),
                "mforces": _stage(self._cat(
                    self._mforces_all, idx, self._nat_cum)),
                "mforce_mask": _stage(torch.repeat_interleave(
                    self._m_flag_t[idx_t], nat_t)),
                "tau": _stage(self._cat(
                    self._tau_all, idx, self._nat_cum)),
                "tau_mask": _stage(torch.repeat_interleave(
                    self._tau_flag_t[idx_t], nat_t)),
                "response_group_ids": _stage(
                    self._response_group_t[idx_t]),
                "has_m": bool(self._m_flag_t[idx_t].any()),
                "has_tau": bool(self._tau_flag_t[idx_t].any()),
            })
        if self._energy_residual_t is not None:
            out["energy_residual"] = _stage(self._energy_residual_t[idx_t])
        if self.contrast_specs is not None:
            out["contrasts"] = [(self.contrast_specs[i], self.natoms[i]) for i in indices]
        if layout is not None:
            return layout.stage(out)
        return out

    _DEVICE_KEYS = ("atom_types", "struct_idx", "pair_i_rad", "pair_j_rad",
                    "rij_rad", "pair_i_ang", "pair_j_ang", "rij_ang",
                    "energy", "natoms", "energy_mask", "energy_weight",
                    "energy_loss_weight", "forces",
                    "force_mask", "virial", "virial_mask", "volumes")
    _SPIN_DEVICE_KEYS = (
        "pair_i_spin", "pair_j_spin", "rij_spin", "spins",
        "spin_tangent", "mforces", "mforce_mask", "tau", "tau_mask",
        "response_group_ids",
    )

    def _basis_impl(self, rij_r, rij_a, direct_radial=False, direct_angular=False):
        """Per-batch Chebyshev/angular basis.

        Per-pair elementwise math — chunking-invariant, so results do not
        depend on how the dataset is batched. ``compile_basis`` may swap in
        a torch.compile'd version of this same method.
        """
        return ops.structural_basis(rij_r,rij_a,self._rc_r,self._rc_a,self._bs_r,self._bs_a,self._l3, direct_radial, direct_angular)

    def set_energy_reference(self, baseline):
        reference = baseline.detach().cpu().double().numpy()
        residual = [energy - counts @ reference if has_energy else 0.0
                    for energy, counts, has_energy in zip(
                        self.energy, self.type_counts, self.has_energy_flag)]
        had_er = self._energy_residual_t is not None
        self._energy_residual_t = torch.as_tensor(residual, dtype=self.dtype)
        self._frozen_inputs = None
        if self._gpu_resident:
            if self._gpu_er is not None and self._gpu_er.shape == self._energy_residual_t.shape:
                self._gpu_er.copy_(self._energy_residual_t)
            else:
                self._gpu_er = self._energy_residual_t.to(self.device)
            if not had_er:
                self._eval_graph_cache.clear()
        else:
            self._eval_graph_cache.clear()

    def compile_basis(self):
        """torch.compile the per-batch basis compute (~4x fewer kernel
        launches per batch). Only used when the training compute itself is
        compiled: Inductor's fusion reassociates float ops, so the compiled
        basis deviates from the eager one at the same ~1e-7 level the
        compiled training compute already introduces. Never enabled in
        eager runs, which keeps eager training exactly chunking-invariant.
        """
        self._basis_fn = torch.compile(self._basis_impl, dynamic=True)
        if self.has_spin:
            self.eval_sums = torch.compile(_batch_evaluation_sums, dynamic=True)

    def _finalize(self, staged: Dict) -> Dict:
        """Device half of collate: ship the staged host tensors to the
        device (async — they are pinned) and compute the batch's basis."""
        dev = self.device
        batch = {"N": staged["N"], "num_structures": staged["num_structures"],
                 "has_e": staged["has_e"], "has_f": staged["has_f"],
                 "has_v": staged["has_v"]}
        if self.has_spin:
            batch["has_m"] = staged["has_m"]
            batch["has_tau"] = staged["has_tau"]
        if "contrasts" in staged:
            batch["contrasts"] = staged["contrasts"]
        keys = self._DEVICE_KEYS + (
            self._SPIN_DEVICE_KEYS if self.has_spin else ())
        if "energy_residual" in staged:
            keys += ("energy_residual",)
        for key in keys:
            t = staged[key]
            batch[key] = (t.to(dev, non_blocking=True) if self._pin
                          else t.to(dev))
        (batch["fk_rad"], batch["fkp_rad"], batch["d12inv_rad"],
         batch["fk_ang"], batch["fkp_ang"], batch["d12inv_ang"],
         batch["blm"]) = self._basis_fn(batch["rij_rad"], batch["rij_ang"])

        return batch

    def collate(self, indices: List[int]) -> Dict:
        """Assemble one batch (on GPU if resident, else CPU+H2D) and compute basis."""
        if self._gpu_resident:
            return self.gather_gpu_batch(indices)
        return self._finalize(self._assemble_cpu(indices))


_PROF = int(os.environ.get("TORCHNEP_PROFILE", "0") or "0")
_SENTINEL = object()


def _timed_iter(gen, sink, sync_cuda):
    """Wrap a batch iterator, splitting wall time between "waiting for /
    finalizing data" (sink[0]) and "the consumer's loop body" (sink[1]).

    With ``sync_cuda`` (TORCHNEP_PROFILE=2) a device synchronize runs at
    both boundaries, converting the CPU walls into true GPU-inclusive
    phase times (at the cost of disabling pipeline overlap — profiling
    mode only).
    """
    gen = iter(gen)
    while True:
        t0 = time.perf_counter()
        item = next(gen, _SENTINEL)
        if sync_cuda:
            torch.cuda.synchronize()
        sink[0] += time.perf_counter() - t0
        if item is _SENTINEL:
            return
        t0 = time.perf_counter()
        yield item
        if sync_cuda:
            torch.cuda.synchronize()
        sink[1] += time.perf_counter() - t0


def iter_collated(data_store, index_lists, *, layout=None):
    """Yield collated device batches for ``index_lists``, in order.

    For a ``StreamDataStore`` the CPU half of each collate (gather + pinning)
    runs in a background thread one batch ahead, overlapping with the
    device compute of the current batch; only the cheap device half
    (async H2D + basis kernels) stays on the caller's thread. Batches are
    identical to calling ``store.collate`` directly — this only changes
    WHEN the CPU work happens, never what it produces.

    For any other store this is a plain sequential collate loop.
    """
    if (not isinstance(data_store, StreamDataStore) or len(index_lists) <= 1
            or (layout is None and getattr(data_store, "_gpu_resident", False))):
        for idx in index_lists:
            yield data_store.collate(idx)
        return

    import queue
    import threading

    q = queue.Queue(maxsize=2)
    stop = threading.Event()

    def _worker():
        try:
            for idx in index_lists:
                if stop.is_set():
                    return
                payload = (data_store._assemble_cpu(idx) if layout is None
                           else data_store._assemble_cpu(idx, layout))
                q.put(("ok", payload))
        except BaseException as e:          # surface in the consumer
            q.put(("err", e))
            return
        q.put(("done", None))

    t = threading.Thread(target=_worker, daemon=True,
                         name="torchnep-stream-prefetch")
    t.start()
    try:
        while True:
            tag, payload = q.get()
            if tag == "done":
                break
            if tag == "err":
                raise payload
            yield data_store._finalize(payload) if layout is None else payload
    finally:
        stop.set()
        # Unblock the worker if it is waiting on a full queue.
        while not q.empty():
            try:
                q.get_nowait()
            except queue.Empty:
                break
        t.join(timeout=5.0)


# ---------------------------------------------------------------------------
# Preprocessing
# ---------------------------------------------------------------------------

def _preprocess_one_frame(args):
    """Worker: build neighbor lists for a single frame. Picklable for mp.Pool."""
    (frame, rc_rad, rc_ang, rc_spin_by_type, max_rc,
     type_names, dtype) = args
    positions = frame["positions"].astype(dtype)
    cell = frame["cell"].astype(dtype)
    atom_types = np.array([type_names.index(s) for s in frame["species"]],
                          dtype=np.int64)
    pair_i, pair_j, rij = build_neighbor_list_np(positions, cell, max_rc)
    dij = np.linalg.norm(rij, axis=1)
    rad_mask = dij < rc_rad
    ang_mask = dij < rc_ang
    s = {
        "natoms": frame["natoms"],
        "atom_types": atom_types,
        "volume": float(abs(np.linalg.det(cell))),   # A**3, used for stress RMSE
        "pair_i_rad": pair_i[rad_mask], "pair_j_rad": pair_j[rad_mask],
        "rij_rad": rij[rad_mask].astype(dtype),
        "pair_i_ang": pair_i[ang_mask], "pair_j_ang": pair_j[ang_mask],
        "rij_ang": rij[ang_mask].astype(dtype),
    }
    if rc_spin_by_type is not None:
        spin_cutoff_type = np.asarray(rc_spin_by_type, dtype=dtype)
        spin_cutoff_pair = 0.5 * (
            spin_cutoff_type[atom_types[pair_i]]
            + spin_cutoff_type[atom_types[pair_j]]
        )
        spin_mask = dij < spin_cutoff_pair
        s.update({
            "pair_i_spin": pair_i[spin_mask],
            "pair_j_spin": pair_j[spin_mask],
            "rij_spin": rij[spin_mask].astype(dtype),
        })
    if "energy" in frame:
        s["energy"] = frame["energy"]
    if "forces" in frame:
        s["forces"] = frame["forces"].astype(dtype)
    if "virial" in frame:
        s["virial"] = frame["virial"].astype(dtype)
    if "spins" in frame:
        s["spins"] = frame["spins"].astype(dtype)
    if "mforces" in frame:
        s["mforces"] = frame["mforces"].astype(dtype)
    if "tau" in frame:
        s["tau"] = frame["tau"].astype(dtype)
    if "spin_tangent" in frame:
        s["spin_tangent"] = frame["spin_tangent"].astype(dtype)
    for key in (
        "response_group", "contrast_spec", "response_batch_group",
        "weight", "energy_weight",
    ):
        if key in frame:
            s[key] = frame[key]
    return s


def _preproc_workers(n_workers=None):
    """Worker count for neighbor-list pools (see preprocess_structures)."""
    if n_workers is not None:
        return n_workers
    # sched_getaffinity respects cgroup/slurm CPU limits;
    # os.cpu_count() reports the whole node and oversubscribes the
    # allocation (e.g. 80 workers fighting over a 24-core cgroup).
    try:
        cpu_total = len(os.sched_getaffinity(0))
    except AttributeError:          # non-Linux
        cpu_total = os.cpu_count() or 1
    local_world = int(os.environ.get("LOCAL_WORLD_SIZE", 1))
    n_workers = max(1, cpu_total // local_world)
    return int(os.environ.get("TORCHNEP_PREPROC_WORKERS", n_workers))


def make_preproc_pool(n_workers=None):
    """A reusable neighbor-list worker pool (fork by default, see
    preprocess_structures), or None when pooling is disabled. Callers that
    preprocess many small chunks (streamed prediction) create it once instead
    of paying the pool start-up per chunk."""
    n_workers = _preproc_workers(n_workers)
    if n_workers <= 1:
        return None
    import multiprocessing as mp
    method = os.environ.get("TORCHNEP_MP_START_METHOD", "fork")
    try:
        ctx = mp.get_context(method)
    except ValueError:
        ctx = mp.get_context("spawn")
    return ctx.Pool(n_workers)


def preprocess_structures(frames, config, dtype=np.float32, n_workers=None,
                          pool=None):
    """Build neighbor lists for all frames, parallelized across CPU cores.

    Per-frame work is embarrassingly parallel. Worker behavior:

    - **Worker count** defaults to ``cpu_count() // LOCAL_WORLD_SIZE`` so
      DDP ranks on the same node don't oversubscribe CPU cores. Override
      with ``TORCHNEP_PREPROC_WORKERS`` env var.

    - **Start method** defaults to ``fork`` (fastest). Workers do pure numpy
      (neighbor list + type lookup) and never touch CUDA, so fork is safe
      even after the parent has initialized CUDA — same pattern used by
      PyTorch's ``DataLoader(num_workers>0)``. Override with
      ``TORCHNEP_MP_START_METHOD=spawn`` on systems where fork-after-CUDA
      behaves pathologically (rare).

    Disable pooling entirely with ``n_workers=1`` (useful for debugging).
    ``pool``: an existing pool from :func:`make_preproc_pool` to reuse (the
    caller owns it); otherwise a pool is created and closed per call.
    """
    rc_rad = config["cutoff_radial"]
    rc_ang = config["cutoff_angular"]
    rc_spin_by_type = (
        list(config.get(
            "spin_cutoff_by_type",
            [float(config.get("spin_cutoff", [rc_rad, rc_ang])[0])]
            * len(config["type_names"]),
        ))
        if config.get("spin_mode", 0) else None
    )
    type_names = config["type_names"]
    max_rc = max(
        rc_rad, rc_ang,
        max(rc_spin_by_type) if rc_spin_by_type is not None else 0.0,
    )
    args = [
        (f, rc_rad, rc_ang, rc_spin_by_type, max_rc, type_names, dtype)
        for f in frames
    ]

    if pool is not None:
        if len(frames) < 64:
            return [_preprocess_one_frame(a) for a in args]
        n_workers = getattr(pool, "_processes", 1) or 1
        return pool.map(_preprocess_one_frame, args,
                        chunksize=max(1, len(frames) // (n_workers * 4)))

    n_workers = _preproc_workers(n_workers)
    if n_workers <= 1 or len(frames) < 64:
        return [_preprocess_one_frame(a) for a in args]

    import multiprocessing as mp
    method = os.environ.get("TORCHNEP_MP_START_METHOD", "fork")
    try:
        ctx = mp.get_context(method)
    except ValueError:
        ctx = mp.get_context("spawn")
    chunksize = max(1, len(frames) // (n_workers * 4))
    with ctx.Pool(n_workers) as pool:
        return pool.map(_preprocess_one_frame, args, chunksize=chunksize)


def compute_max_neighbors(structures):
    """Return (max_NN_radial, max_NN_angular) over all structures.

    ``max_NN_radial`` also covers the spin neighbor list because GPUMD uses
    the first exported capacity for radial/spin storage.
    """
    max_rad = max_ang = 0
    for s in structures:
        n = s["natoms"]
        if len(s["pair_i_rad"]) > 0:
            counts = np.bincount(s["pair_i_rad"], minlength=n)
            max_rad = max(max_rad, int(counts.max()))
        if len(s.get("pair_i_spin", ())) > 0:
            counts = np.bincount(s["pair_i_spin"], minlength=n)
            max_rad = max(max_rad, int(counts.max()))
        if len(s["pair_i_ang"]) > 0:
            counts = np.bincount(s["pair_i_ang"], minlength=n)
            max_ang = max(max_ang, int(counts.max()))
    return max_rad, max_ang


def fit_energy_baseline_frames(frames, type_names, *, reduce_device=None):
    """Minimum-norm reference energies in the training per-structure E/N metric."""
    labelled = (frame for frame in frames
                if "energy" in frame and frame.get("energy_weight", 1.0) > 0)
    num_types = len(type_names)
    type_index = {name: index for index, name in enumerate(type_names)}
    width = num_types + 1
    rows = np.empty((0, width), dtype=np.float64)
    num_rows = 0
    # Merge QR factors of [composition | E/N] in bounded memory without
    # squaring singular values or changing the fit's numerical rank cutoff.
    while chunk := list(islice(labelled, 4096)):
        block = np.zeros((len(chunk), width), dtype=np.float64)
        for row, frame in zip(block, chunk):
            species = frame["species"]
            for name in species:
                row[type_index[name]] += 1.0
            row[-1] = frame["energy"]
            row *= (frame.get("weight", 1.0) * math.sqrt(frame.get("energy_weight", 1.0))
                    / len(species))
        rows = np.linalg.qr(np.vstack((rows, block)), mode="r")
        num_rows += len(chunk)
    if reduce_device is not None:
        import torch.distributed as dist

        packet = torch.zeros((width + 1, width), dtype=torch.float64,
                             device=reduce_device)
        packet[:len(rows)] = torch.from_numpy(rows).to(reduce_device)
        packet[-1, 0] = num_rows
        packets = [torch.empty_like(packet) for _ in range(dist.get_world_size())]
        dist.all_gather(packets, packet)
        gathered = torch.stack(packets).cpu().numpy()
        num_rows = int(gathered[:, -1, 0].sum())
        rows = gathered[:, :-1].reshape(-1, width)
    if not num_rows:
        return np.zeros(num_types, dtype=np.float64)
    rcond = np.finfo(np.float64).eps * max(num_rows, num_types)
    baseline, _, rank, _ = np.linalg.lstsq(rows[:, :-1], rows[:, -1], rcond=rcond)
    if not np.isfinite(baseline).all():
        raise ValueError("energy_reference fit requires finite training energies")
    if rank < num_types and int(os.environ.get("RANK", "0")) == 0:
        warnings.warn(
            f"energy_reference fit rank {rank} of {num_types}, using the "
            "minimum-norm solution for the training compositions",
            RuntimeWarning,
        )
    return baseline


def validate_spin_frames(frames, source_name):
    """Fail closed when an O/C dataset contains frames without spin vectors."""
    missing = [
        index for index, frame in enumerate(frames) if "spins" not in frame
    ]
    if missing:
        preview = ", ".join(str(index) for index in missing[:5])
        suffix = "..." if len(missing) > 5 else ""
        raise ValueError(
            f"model nep_spin requires spins in every {source_name} frame; "
            f"missing at indices {preview}{suffix}"
        )


def validate_response_group_disjoint(train_frames, valid_frames):
    """Reject response trajectories split across explicit train/valid files."""
    train_groups = {
        frame["response_group"]
        for frame in train_frames if "response_group" in frame
    }
    valid_groups = {
        frame["response_group"]
        for frame in valid_frames if "response_group" in frame
    }
    shared_profiles = {f["response_profile"] for f in train_frames if "response_profile" in f} & {
        f["response_profile"] for f in valid_frames if "response_profile" in f}
    if shared_profiles:
        raise ValueError(f"response profiles shared with validation: {sorted(shared_profiles)}")
    overlap = sorted(train_groups & valid_groups)
    if overlap:
        preview = ", ".join(map(str, overlap[:5]))
        suffix = "..." if len(overlap) > 5 else ""
        raise ValueError(
            "train and validation files share response_group values: "
            f"{preview}{suffix}"
        )


def validate_response_holdout(response_frames, valid_frames):
    """Reject shared response metadata or identical configurations in the holdout."""
    validate_response_group_disjoint(response_frames, valid_frames)

    def geometry(frame):
        return (tuple(frame["species"]),
                np.round(frame["positions"], 8).tobytes(),
                np.round(frame["cell"], 8).tobytes(),
                np.round(frame.get("spins", []), 8).tobytes())

    response_keys = {geometry(frame) for frame in response_frames}
    if any(geometry(frame) in response_keys for frame in valid_frames):
        raise ValueError("response.xyz shares a structure/spin frame with validation")


def record_response_split(lineage, indices):
    lineage["validation_indices_sha256"] = hashlib.sha256(
        np.asarray(indices, dtype="<i8").tobytes()).hexdigest()


def build_data_lineage(data_file, valid_file, valid_ratio,
                       energy_key="energy", response_weight=0.0, response_file=None,
                       soc_rotation_weight=0.0, soc_rotation_file=""):
    """Content-address the data contract saved in a training checkpoint."""
    def _identity(path):
        digest = hashlib.sha256()
        with open(path, "rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        return {
            "path": os.path.realpath(path),
            "sha256": digest.hexdigest(),
        }

    result = {
        "schema": "torchnep-data-lineage-v1",
        "data": _identity(data_file),
        "validation": _identity(valid_file) if valid_file is not None else None,
        "valid_ratio": valid_ratio,
        "energy_key": energy_key,
    }
    if response_weight > 0:
        result["response"] = _identity(required_response_path(data_file, response_file))
    if soc_rotation_weight > 0:
        if not soc_rotation_file or not os.path.isfile(soc_rotation_file):
            raise ValueError(f"soc_rotation_file does not exist: {soc_rotation_file}")
        result["soc_rotation"] = _identity(soc_rotation_file)
    return result


def load_soc_rotation_dataset(config, energy_key="energy", config_file=None):
    """Load and validate the explicit low-risk whitelist for SO(3) spin regularization."""
    weight = float(config.get("lambda_soc_rotation", 0.0))
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("lambda_soc_rotation must be finite and non-negative")
    validate_soc_rotation_every(config.get("soc_rotation_every", 1))
    if weight == 0.0:
        return []
    if not config.get("spin_mode", 0) or config.get("spin_soc", 0) != 1:
        raise ValueError("lambda_soc_rotation requires model nep_spin with spin_soc 1")
    raw_path = config.get("soc_rotation_file", "")
    if not raw_path:
        raise ValueError("lambda_soc_rotation > 0 requires soc_rotation_file")
    path = os.fspath(raw_path)
    if not os.path.isabs(path) and not os.path.isfile(path) and config_file is not None:
        candidate = os.path.join(os.path.dirname(os.path.abspath(config_file)), path)
        if os.path.isfile(candidate):
            path = candidate
    if not os.path.isfile(path):
        raise ValueError(f"soc_rotation_file does not exist: {raw_path}")
    frames = read_xyz(path, energy_key=energy_key, spin_mode=1)
    if not frames:
        raise ValueError(f"soc_rotation_file contains no frames: {path}")
    validate_spin_frames(frames, "soc_rotation")
    declared = set(config["type_names"])
    active_species = set(config.get("spin_type") or config["type_names"])
    has_active_spin = False
    for index, frame in enumerate(frames):
        for key in ("positions", "cell", "spins"):
            if not np.isfinite(np.asarray(frame[key])).all():
                raise ValueError(f"soc_rotation frame {index} has non-finite {key}")
        unknown = set(frame["species"]) - declared
        if unknown:
            raise ValueError(f"soc_rotation frame {index} uses undeclared species: {sorted(unknown)}")
        if not has_active_spin and any(
            sp in active_species and float(np.linalg.norm(spin)) > 1e-12
            for sp, spin in zip(frame["species"], frame["spins"])
        ):
            has_active_spin = True
    if not has_active_spin:
        raise ValueError("soc_rotation_file must contain at least one active nonzero spin")
    return frames


def sample_so3_matrices(count: int, *, generator: torch.Generator, device, dtype) -> torch.Tensor:
    """Sample Haar-uniform proper 3x3 rotation matrices on SO(3)."""
    if count <= 0:
        return torch.empty((0, 3, 3), device=device, dtype=dtype)
    z = torch.randn((count, 3, 3), generator=generator, dtype=torch.float64)
    q, r = torch.linalg.qr(z)
    diag = torch.diagonal(r, dim1=-2, dim2=-1)
    sign = torch.where(diag >= 0, torch.ones_like(diag), -torch.ones_like(diag))
    q = q * sign.unsqueeze(-2)
    det = torch.linalg.det(q)
    flip = torch.where(det < 0, -torch.ones_like(det), torch.ones_like(det))
    q = torch.cat((q[..., :1] * flip[:, None, None], q[..., 1:]), dim=-1)
    return q.to(device=device, dtype=dtype)


def _soc_rotation_step_indices(n_local: int, num_steps: int, seed: int) -> List[List[int]]:
    """Assign local whitelist frames evenly across optimizer steps within an epoch."""
    if num_steps <= 0 or n_local <= 0:
        return []
    g = torch.Generator()
    g.manual_seed(int(seed))
    if n_local <= num_steps:
        selected: List[List[int]] = []
        while len(selected) < num_steps:
            order = torch.randperm(n_local, generator=g).tolist()
            for idx in order:
                selected.append([idx])
                if len(selected) == num_steps:
                    break
        return selected
    order = torch.randperm(n_local, generator=g).tolist()
    quotient, remainder = divmod(n_local, num_steps)
    result: List[List[int]] = []
    cursor = 0
    for step in range(num_steps):
        width = quotient + (1 if step < remainder else 0)
        result.append(order[cursor:cursor + width])
        cursor += width
    return result


def _soc_rotation_hinge_loss(raw_model, rot_store, indices, *, deadzone_ev: float,
                             generator: torch.Generator, backend: str,
                             real_flags=None):
    """Evaluate squared dead-zone hinge over rotated whitelist frames."""
    rot_batch = rot_store.collate(indices)
    rots = sample_so3_matrices(
        rot_batch["num_structures"],
        generator=generator,
        device=rot_batch["spins"].device,
        dtype=rot_batch["spins"].dtype,
    )
    delta_epa = raw_model.compute_so3_spin_energy_delta(rot_batch, rots, backend=backend)
    hinge = torch.relu(delta_epa.abs() - float(deadzone_ev)).square()
    if real_flags is None:
        return hinge.mean()
    mask = torch.tensor(
        [bool(real_flags[i]) for i in indices],
        dtype=hinge.dtype, device=hinge.device,
    )
    return (hinge * mask).sum() + delta_epa.sum() * 0.0


def response_data_path(data_file):
    """The response dataset lives beside train.xyz, never in the output dir."""
    return os.path.join(os.path.dirname(os.path.abspath(data_file)), "response.xyz")


def required_response_path(data_file, response_file):
    path = response_data_path(data_file) if response_file is None else os.fspath(response_file)
    if not os.path.isfile(path):
        if response_file is None:
            raise ValueError("lambda_spin_response > 0 requires response.xyz beside train.xyz")
        raise ValueError(f"response_file does not exist: {path}")
    return path


def load_response_dataset(config, data_file, valid_frames, energy_key="energy", response_file=None):
    """Load complete response groups without adding ordinary observations."""
    weight = float(config.get("lambda_spin_response", 0.0))
    if not math.isfinite(weight) or weight < 0:
        raise ValueError("lambda_spin_response must be finite and non-negative")
    if weight == 0:
        return [], []
    if config.get("spin_mode", 0) != 1:
        raise ValueError("lambda_spin_response requires model nep_spin")
    path = required_response_path(data_file, response_file)
    frames = read_xyz(path, energy_key=energy_key, spin_mode=1)
    for index, frame in enumerate(frames):
        required = (("spins",) if config.get("spin_response_target") == "contrast"
                    else ("energy", "forces", "spins", "mforces"))
        missing = [key for key in required if key not in frame]
        if missing:
            raise ValueError(
                f"response.xyz frame {index} is missing required labels: "
                + ", ".join(missing))
        for key in required:
            value = np.asarray(frame[key])
            expected = () if key == "energy" else (frame["natoms"], 3)
            if value.shape != expected or not np.isfinite(value).all():
                raise ValueError(
                    f"response.xyz frame {index}: {key} must be finite "
                    f"with shape {expected}")
    validate_spin_frames(frames, "response")
    active = config.get("spin_type")
    target = config.get("spin_response_target", "mforce")
    selected = select_response_frames(frames, active, target)
    if not selected or len(selected) != len(frames):
        kind = target if target in ("contrast", "energy") else "rotation"
        raise ValueError(f"response.xyz must contain only complete {kind} response groups")
    if valid_frames is not None:
        validate_response_holdout(selected, valid_frames)
    validation = (select_response_frames(valid_frames, active, target)
                  if valid_frames is not None else [])
    return selected, validation


def validate_resume_data_lineage(saved, current):
    """Require content-addressed lineage and the same scientific split."""
    if not isinstance(saved, dict) or "data" not in saved:
        raise ValueError("checkpoint is missing content-addressed data lineage")
    if saved != current:
        raise ValueError(
            "training/validation data content or split changed since the "
            "checkpoint was saved; start a new run or fine-tune instead. "
            f"saved={saved}, current={current}")


def _gpumd_spin_reference_normals(size):
    """GPUMD c516's fixed MT19937 seed and libstdc++ float normal stream."""
    rng = np.random.RandomState(12345678)
    values = np.empty(size, dtype=np.float32)
    offset = 0
    while offset < size:
        pairs = rng.randint(0, 2**32, ((size - offset + 1) // 2, 2), dtype=np.uint32)
        uniform = pairs.astype(np.float32) * np.float32(2**-32)
        pairs = 2 * np.minimum(uniform, np.float32(1 - 2**-24)) - 1
        radius2 = pairs[:, 0] ** 2 + pairs[:, 1] ** 2
        accepted = (radius2 > 0) & (radius2 <= 1)
        radius2 = radius2[accepted]
        scale = np.sqrt(-2 * np.log(radius2) / radius2)
        samples = (pairs[accepted, ::-1] * scale[:, None]).ravel()[:size - offset]
        values[offset:offset + samples.size] = samples
        offset += samples.size
    return values


@torch.no_grad()
def _q_scaler_reference(model, gpumd_init):
    c2, c3, spin = model.c_param_2, model.c_param_3, model.spin_descriptor
    if not gpumd_init:
        return c2, c3, spin
    if spin is None:
        return torch.ones_like(c2), torch.ones_like(c3) if c3 is not None else None, None

    reference = deepcopy(spin)
    c_sp = reference.c_spin
    num_types, _, spin_c, spin_k = c_sp.shape
    projections = (reference.weights, reference.center_mix)
    # GPUMD draws ANN weights first, then c2, c3 (channel/basis/pair), then c_spin (pair/channel/basis),
    # then weights and center_mix.
    offset = model.num_types * model.num_neurons * (model.dim + 1)
    size = offset + c2.numel() + c3.numel() + c_sp.numel() + sum(p.numel() for p in projections)
    draws = _gpumd_spin_reference_normals(size)[offset:]
    coefficients = []
    for param in (c2, c3):
        channels, basis = param.shape[-2:]
        values = 0.01 * draws[:param.numel()].reshape(channels, basis, -1)
        values[np.arange(channels), np.arange(channels) % basis, :] += 1
        coefficients.append(torch.from_numpy(values.transpose(2, 0, 1).reshape(param.shape)).to(param))
        draws = draws[param.numel():]
    from .spin_schema import spin_radial_dct_basis
    base = spin_radial_dct_basis(spin_c, spin_k, scale=1.0).astype(np.float32)
    noise = np.float32(0.01) * draws[:c_sp.numel()].reshape(num_types, num_types, spin_c, spin_k)
    draws = draws[c_sp.numel():]
    c_sp_ref = torch.from_numpy(base[None, None, :, :] + noise).to(c_sp)
    reference.c_spin.copy_(c_sp_ref)
    for param, scale in zip(projections, (0.2, 0.2)):
        values = draws[:param.numel()].reshape(param.shape) * np.float32(scale)
        param.copy_(torch.from_numpy(values))
        draws = draws[param.numel():]
    return coefficients[0], coefficients[1], reference


@torch.no_grad()
def compute_q_scaler(model, data_store, batch_size=1000, backend="loop",
                     gpumd_init=False, return_rms=False):
    """Compute descriptor min/max across training set.

    Uses the cached-basis path (reusing data_store's precomputed Chebyshev +
    angular basis) — orders of magnitude faster than recomputing from rij.

    ``batch_size`` is a q-scaler-only knob; independent from the training
    batch size because q-scaler has no backward and can tolerate much bigger
    batches (default 1000). Set smaller if GPU memory is tight.
    ``backend`` should match the training backend so the type-pair contraction
    order of operations (and hence the floating-point accumulation) is the
    same as what training will see.

    ``gpumd_init`` selects how the descriptor coefficients are set for this
    pass. False uses the model's actual coefficients. True uses GPUMD's
    all-one reference for ordinary NEP or its fixed descriptor reference for Spin.
    """
    model.eval()
    dev = next(model.parameters()).device
    dtype = next(model.parameters()).dtype
    q_min = torch.full((model.dim,), float("inf"), dtype=dtype, device=dev)
    q_max = torch.full((model.dim,), float("-inf"), dtype=dtype, device=dev)
    q_square_sum = (
        torch.zeros(model.dim, dtype=dtype, device=dev)
        if return_rms else None
    )
    q_count = 0

    c2, c3, spin_descriptor = _q_scaler_reference(model, gpumd_init)

    for start in range(0, data_store.n, batch_size):
        end = min(start + batch_size, data_store.n)
        batch = data_store.collate(list(range(start, end)))
        q = ops.compute_descriptors_cached(
            batch["fk_rad"], batch["fk_ang"], batch["blm"],
            batch["pair_i_rad"], batch["pair_j_rad"],
            batch["pair_i_ang"], batch["pair_j_ang"],
            batch["atom_types"], batch["N"],
            c2, c3,
            model.n_max_radial, model.n_max_angular,
            model.l_max_3b,
            model.has_q_222, model.has_q_1111, model.has_q_112,
            model.num_lm, model._c3b, model._c4b, model._c5b,
            model._c4b2,
            dtype, dev,
            backend=backend,
            has_q_123=model.has_q_123,
            has_q_233=model.has_q_233,
            has_q_134=model.has_q_134,
        )
        if spin_descriptor is not None:
            rij_spin = model._spin_descriptor_coordinates(
                batch["rij_spin"], batch["pair_i_spin"],
                batch["pair_j_spin"], batch["atom_types"],
            )
            q_spin = spin_descriptor(
                rij_spin, batch["pair_i_spin"],
                batch["pair_j_spin"], batch["spins"], batch["N"],
                batch["atom_types"], model.spin_dof_type_active,
            )
            q = torch.cat((q, q_spin), dim=-1)
        q_min = torch.min(q_min, q.min(0).values)
        q_max = torch.max(q_max, q.max(0).values)
        if return_rms:
            q_square_sum.add_(q.square().sum(0))
            q_count += q.shape[0]

    model.train()
    if return_rms:
        if q_count == 0:
            raise ValueError("cannot compute q RMS from an empty dataset")
        return q_min, q_max, (q_square_sum / q_count).sqrt()
    return q_min, q_max


@torch.no_grad()
def align_finetune_energy_reference(model, data_store, fitted_reference,
                                   batch_size, backend, *, sharded=False):
    """Use GPUMD's ordinary NEP fine-tune reference on the target data."""
    stats = torch.zeros((2, model.num_types), dtype=torch.float64,
                        device=model.b1.device)
    was_training = model.training
    model.eval()
    try:
        for start in range(0, data_store.n, batch_size):
            indices = list(range(start, min(start + batch_size, data_store.n)))
            batch = data_store.collate(indices)
            result = model.compute_properties_cached(
                batch, need_forces=False, backend=backend, include_baseline=False)
            weight = batch["energy_loss_weight"].double() / batch["natoms"]
            atom_weight = weight[batch["struct_idx"]]
            types = batch["atom_types"]
            stats[0].index_add_(0, types, atom_weight * result["Ei"].double())
            stats[1].index_add_(0, types, atom_weight)
    finally:
        model.train(was_training)
    if sharded:
        torch.distributed.all_reduce(stats)
    if not stats[1].any():
        return
    shift = torch.where(stats[1] > 0, stats[0] / stats[1], 0.0)
    reference = torch.as_tensor(fitted_reference, device=stats.device) - shift
    if not torch.isfinite(reference).all():
        raise ValueError("fine-tune energy_reference alignment is not finite")
    model.set_energy_baseline(reference)


@torch.no_grad()
def recompute_b1_shift(raw_model, data_store, batch_size, backend):
    """Set the energy offset ``b1`` to its analytical optimum (GPUMD-style).

    ``b1`` is not a gradient-trained parameter — its gradient is tiny (the
    mean per-atom energy error) so Adam moves it slowly, which on some datasets
    leaves the predicted energies globally shifted. Instead we solve the 1-D
    least-squares offset in closed form each epoch: the optimal shift is the
    (current) mean per-atom residual, and since the predicted energy already
    contains ``b1`` it is an additive correction

        b1 <- b1 + weighted_mean(E_pred/Na - E_ref/Na, energy_weight).

    This mirrors GPUMD, which recomputes the energy shift every generation so
    the energy loss is offset-free and the overall level cannot drift.
    Returns the new b1 value (float).
    """
    was_training = raw_model.training
    raw_model.eval()
    dev = raw_model.b1.device
    dtype = raw_model.b1.dtype
    num = torch.zeros((), dtype=dtype, device=dev)
    den = torch.zeros_like(num)
    for start in range(0, data_store.n, batch_size):
        end = min(start + batch_size, data_store.n)
        batch = data_store.collate(list(range(start, end)))
        e_mask = batch["energy_mask"]
        if not bool(e_mask.any()):
            continue
        res = raw_model.compute_properties_cached(
            batch, need_forces=False, need_virial=False, backend=backend,
            include_baseline="energy_residual" not in batch)
        e_pa_pred = res["Etot"] / batch["natoms"]
        e_pa_ref = batch.get("energy_residual", batch["energy"]) / batch["natoms"]
        diff = (e_pa_pred - e_pa_ref)[e_mask]
        weight = batch["energy_weight"][e_mask]
        num = num + (diff * weight).sum()
        den = den + weight.sum()
    if den > 0:
        raw_model.b1.add_(num / den)
    if was_training:
        raw_model.train()
    return float(raw_model.b1.item())


# ---------------------------------------------------------------------------
# LR scheduler helpers
# ---------------------------------------------------------------------------

def _default_alloc_conf():
    """Default the CUDA caching allocator to expandable_segments.

    Batches have a different shape every step, so the block-pool
    allocator fragments badly — measured on unep16: reserved memory 26
    GiB for 5.7 GiB actually allocated at batch 512; expandable segments
    collapse that to ~6.3 GiB at identical speed. Applied only when the
    user has not set PYTORCH_ALLOC_CONF / PYTORCH_CUDA_ALLOC_CONF
    themselves, on CUDA (not ROCm), and only before the CUDA context
    exists (the allocator reads the env once at first use).
    """
    if ("PYTORCH_ALLOC_CONF" in os.environ
            or "PYTORCH_CUDA_ALLOC_CONF" in os.environ):
        return
    if torch.version.hip is not None or not torch.cuda.is_available():
        return
    if torch.cuda.is_initialized():
        return
    os.environ["PYTORCH_ALLOC_CONF"] = "expandable_segments:True"


from .joint_update import configure_joint_update, optimizer_step


def _make_optimizer(named_params, lr, weight_decay, *, force_adamw: bool = False):
    """Adam (weight_decay=0) or AdamW (>0), fused for CUDA float32.

    weight_decay > 0 switches to AdamW (decoupled decay, the MACE-style
    regularizer): plain-Adam L2-in-the-gradient gets rescaled by the
    second-moment normalization, so decay strength would vary per
    parameter — AdamW applies it directly to the weights. With
    weight_decay = 0 both optimizers are identical.

    ALL trainable parameters decay, including the b0 biases (b1 is not
    in the optimizer — it is solved analytically). A bias-exempt group
    was tried and rejected: it fit the training set identically but lost
    ~30-40% on validation/independent-test energies (unep16, 2 seeds) —
    for this architecture the thresholds b0 need the same shrinkage
    pressure as the weights, matching GPUMD's all-parameter
    regularization.

    ``fused=True`` runs the whole update as one kernel per device/dtype
    group instead of several ``foreach`` launches per state tensor — same
    algorithm, only the arithmetic grouping differs. PyTorch's fused Adam
    path is not reliable for this model's float64 training state, so float64
    deliberately uses the regular optimizer. The try/except keeps older
    builds or exotic device combos on the default path.
    """
    params = [p for _, p in named_params]
    cls = torch.optim.AdamW if (weight_decay > 0 or force_adamw) else torch.optim.Adam
    kwargs = dict(lr=lr, weight_decay=weight_decay, amsgrad=True)
    if (params and params[0].device.type == "cuda"
            and all(p.dtype == torch.float32 for p in params)):
        try:
            return cls(params, fused=True, **kwargs)
        except (RuntimeError, TypeError, ValueError):
            pass
    return cls(params, **kwargs)


@torch.no_grad()
def _apply_extra_decoupled_wd(extra_wd_entries, lr: float, base_wd: float, ok_factor=None):
    """Apply masked extra decoupled decay before AdamW.step() on non-fused paths."""
    if not extra_wd_entries or lr == 0.0:
        return
    denom = 1.0 - float(lr) * float(base_wd)
    if denom <= 0.0:
        raise ValueError("lr * weight_decay must be < 1")
    coef = float(lr) / denom
    for param, extra in extra_wd_entries:
        if ok_factor is None:
            factor = 1.0 - coef * extra
        else:
            factor = 1.0 - ok_factor.to(device=extra.device, dtype=extra.dtype) * (coef * extra)
        param.mul_(factor.to(dtype=param.dtype))


def _make_lr_scheduler(optimizer, mode, factor, patience, min_lr):
    """Build the LR scheduler — "plateau" (default) or "step".

    "plateau" -> ReduceLROnPlateau(factor, patience, min_lr=min_lr).
    "step"    -> StepLR(step_size=patience, gamma=factor); min_lr enforced
                manually after each step() via _scheduler_step (StepLR has
                no min_lr).

    ``patience`` is shared between the two modes: for plateau it is the
    number of non-improving epochs before LR is reduced; for step it is the
    interval between scheduled reductions.
    """
    if mode == "step":
        return torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=patience, gamma=factor)
    return torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=factor,
        patience=patience, min_lr=min_lr)


def _scheduler_step(scheduler, avg_loss, mode, optimizer, min_lr):
    """Advance the scheduler; for 'step' mode, clamp LR at min_lr manually."""
    if mode == "step":
        scheduler.step()
        for pg in optimizer.param_groups:
            if pg["lr"] < min_lr:
                pg["lr"] = min_lr
    else:
        scheduler.step(avg_loss)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _save_checkpoint(path, model, optimizer, scheduler, epoch, best_loss, *,
                     loss_weights, best_true_loss, run_seed, best_valid_loss,
                     valid_info, schedule_state, early_stop_state,
                     in_stage2=False, swa_model=None, start_stage2=None):
    """Write a full training checkpoint.

    ``scheduler`` must be the ACTIVE one (stage2_scheduler while in stage 2,
    lr_scheduler otherwise); ``in_stage2`` records which it was so the load
    side can restore the state into the right object.

    ``start_stage2`` records the EFFECTIVE stage-2 start epoch — it can be
    earlier than nep.in's value when a stage-1 early stop jumped into stage 2
    ahead of schedule. The load side restores it only for checkpoints already
    in stage 2, so a resumed run stays there (stage-1 checkpoints defer to
    nep.in, keeping the documented redo-stage-2-with-edited-settings flow).
    """
    m = model._orig_mod if hasattr(model, "_orig_mod") else model
    m = m.module if hasattr(m, "module") else m
    state = {
        "epoch": epoch,
        "best_loss": best_loss,
        "model_state": m.state_dict(),
        "model_signature": m.architecture_signature(),
        "optimizer_state": optimizer.state_dict(),
        "in_stage2": in_stage2,
        "run_seed": run_seed,
        "start_stage2": start_stage2,
        "scheduler_state": scheduler.state_dict(),
        "loss_weights": loss_weights,
        "best_true_loss": best_true_loss,
        "best_valid_loss": best_valid_loss,
        "valid_info": valid_info,
        "schedule_state": schedule_state,
        "early_stop_state": early_stop_state,
    }
    joint = getattr(optimizer, "joint_rank4", None)
    if joint is not None:
        state["joint_rank4"] = joint.state_dict()
    if swa_model is not None:
        state["swa_state"] = swa_model.state_dict()
    best_model_path = os.path.join(
        os.path.dirname(os.path.abspath(path)), "nep_best.txt")
    if os.path.exists(best_model_path):
        with open(best_model_path) as stream:
            state["best_model_text"] = stream.read()
    torch.save(state, path)


def _read_resume_metadata(path):
    payload = torch.load(path, map_location="cpu", weights_only=False)
    if payload.get("run_seed") is None:
        raise ValueError("checkpoint is missing run_seed")
    if not isinstance(payload.get("model_signature"), dict):
        raise ValueError("checkpoint is missing model_signature")
    return payload["run_seed"], payload["model_signature"]


def _load_checkpoint(path, model, optimizer, swa_model, device):
    """Load a checkpoint so the run continues exactly where it stopped.

    The optimizer state carries the lr of the checkpoint moment — nep.in's
    lr is never re-applied on resume. The raw scheduler state is returned so
    the caller can first decide whether the scheduler configuration changed:
    identical semantics restore strictly; an intentional config change starts
    a fresh scheduler. SWA state is restored when both sides have it.

    Returns a dict with epoch / best_loss / best_true_loss / loss_weights /
    in_stage2.
    """
    ckpt = torch.load(path, map_location=device, weights_only=False)
    m = model._orig_mod if hasattr(model, "_orig_mod") else model
    m = m.module if hasattr(m, "module") else m
    required = {
        "epoch", "best_loss", "model_state", "model_signature", "optimizer_state",
        "in_stage2", "run_seed", "start_stage2", "scheduler_state", "loss_weights",
        "best_true_loss", "best_valid_loss", "valid_info", "schedule_state", "early_stop_state",
    }
    missing = required - ckpt.keys()
    if missing:
        raise ValueError("checkpoint is missing required fields: " + ", ".join(sorted(missing)))
    if ckpt["model_signature"] != m.architecture_signature():
        raise ValueError("checkpoint architecture does not match the current config")
    if ckpt["run_seed"] is None:
        raise ValueError("checkpoint is missing run_seed")
    if not isinstance(ckpt["valid_info"], dict) or "data" not in ckpt["valid_info"]:
        raise ValueError("checkpoint is missing content-addressed data lineage")
    if (not isinstance(ckpt["schedule_state"], dict)
            or ckpt["schedule_state"].keys() != {"stage2_start", "use_swa"}):
        raise ValueError("checkpoint has an unsupported schedule_state")
    if ckpt["scheduler_state"] is None:
        raise ValueError("checkpoint is missing scheduler_state")
    model_state = ckpt["model_state"]
    joint = getattr(optimizer, "joint_rank4", None)
    if (joint is not None) != (ckpt.get("joint_rank4") is not None):
        raise ValueError("resume requires the same joint_rank4 setting; use finetune_from to change optimizer")
    m.load_state_dict(model_state)
    optimizer.load_state_dict(ckpt["optimizer_state"])
    if joint is not None:
        joint.load_state_dict(ckpt["joint_rank4"])
    in_stage2 = ckpt["in_stage2"]
    if swa_model is not None and ckpt.get("swa_state") is not None:
        try:
            swa_model.load_state_dict(ckpt["swa_state"])
        except (KeyError, ValueError, RuntimeError) as error:
            raise ValueError(
                "checkpoint SWA state does not match the current model"
            ) from error
    return {
        "epoch": ckpt["epoch"],
        "best_loss": ckpt["best_loss"],
        "best_true_loss": ckpt["best_true_loss"],
        "loss_weights": ckpt["loss_weights"],
        "in_stage2": in_stage2,
        "run_seed": ckpt["run_seed"],
        "best_valid_loss": ckpt["best_valid_loss"],
        "valid_info": ckpt["valid_info"],
        "schedule_state": ckpt["schedule_state"],
        "early_stop_state": ckpt["early_stop_state"],
        "has_swa_state": ckpt.get("swa_state") is not None,
        "best_model_text": ckpt.get("best_model_text"),
        "scheduler_state": ckpt["scheduler_state"],
        "start_stage2": ckpt["start_stage2"],
    }


def _restore_scheduler_state(info, lr_scheduler, stage2_scheduler):
    """Strictly restore the active scheduler for an unchanged objective."""
    target = (
        stage2_scheduler
        if info["in_stage2"] and stage2_scheduler is not None
        else lr_scheduler
    )
    state = info.get("scheduler_state")
    if target is None:
        return
    if state is None:
        raise ValueError("checkpoint is missing scheduler_state")
    try:
        target.load_state_dict(state)
    except (KeyError, ValueError, TypeError) as error:
        raise ValueError(
            "checkpoint scheduler_state is incompatible or corrupted"
        ) from error


def _finetune_architecture_signature(signature):
    """Strip additive spin_wall overlay from a checkpoint architecture signature.

    ``spin_wall`` has no trainable parameters or tensor-shape impact, so
    ``finetune_from`` may re-resolve ``spin_wall auto`` on a new dataset or
    update wall bounds/stiffnesses while keeping strict checks on every
    descriptor and network architecture field.
    """
    if not isinstance(signature, dict):
        return signature
    spin = signature.get("spin")
    if not isinstance(spin, dict) or "spin_wall" not in spin:
        return signature
    stripped = dict(signature)
    stripped_spin = dict(spin)
    stripped_spin.pop("spin_wall", None)
    stripped["spin"] = stripped_spin
    return stripped


def _load_finetune_weights(target, path, device):
    """Load fine-tune weights, allowing additive spin_wall updates across runs."""
    if not path.endswith(".pt"):
        target.load_weights_from_nep_txt(path, allow_spin_wall_mismatch=True)
        return
    payload = torch.load(path, map_location=device, weights_only=False)
    if "model_state" not in payload or "model_signature" not in payload:
        raise ValueError(".pt weights require model_state and model_signature")
    if (_finetune_architecture_signature(payload["model_signature"])
            != _finetune_architecture_signature(target.architecture_signature())):
        raise ValueError("fine-tune architecture does not match the current config")
    state = payload["model_state"]
    target.load_state_dict(state, strict=True)


def _trim_loss_log(path, last_epoch):
    """Drop loss.out rows past ``last_epoch``.

    A run killed between a checkpoint and the next one has logged epochs the
    resumed run will retrain; without trimming, those epochs would appear
    twice in the file.
    """
    if not os.path.exists(path):
        return
    with open(path) as f:
        lines = f.readlines()
    kept = []
    for ln in lines:
        try:
            ep = int(ln.split()[0])
        except (ValueError, IndexError):
            kept.append(ln)  # header
            continue
        if ep <= last_epoch:
            kept.append(ln)
    if len(kept) != len(lines):
        with open(path, "w") as f:
            f.writelines(kept)


def _batch_objective(batch, result, spin_mode, active_types, weights,
                     has_forces, has_virial, has_mforces, has_tau,
                     global_counts=None, world_size=1):
    """Training loss and detached statistics needed after the optimizer step."""
    cur_pref_e, cur_pref_f, cur_pref_v, cur_pref_m, cur_pref_tau = weights
    dtype = result["Etot"].dtype
    e_pa_pred = result["Etot"] / batch["natoms"]
    e_pa_ref = batch["energy_residual"] / batch["natoms"]
    # Padding-only ranks must still backpropagate through the DDP forward.
    loss = (e_pa_pred.new_zeros(()) if global_counts is None
            else result["Etot"].sum() * 0.0)
    m_le = m_resid = m_lf = m_lv = m_ls = None
    if batch["has_e"]:
        emf = batch["energy_mask"].to(dtype)
        ne_b = emf.sum() if global_counts is None else global_counts[0]
        de = (e_pa_pred - e_pa_ref) * emf
        de_squared = de.square()
        energy_sse = (de_squared * batch["energy_loss_weight"]).sum()
        loss = loss + cur_pref_e * energy_sse / ne_b
        if not spin_mode:
            m_le = (de_squared * batch["energy_weight"]).sum()
        m_resid = (de * batch["energy_weight"]).sum()

    if has_forces and batch["has_f"]:
        fmf = batch["force_mask"].to(dtype).unsqueeze(-1)
        nf_b = fmf.sum() if global_counts is None else global_counts[1]
        df = (result["forces"] - batch["forces"]) * fmf
        loss = loss + cur_pref_f * ((df ** 2).sum() / (3.0 * nf_b))
        if not spin_mode:
            m_lf = (df ** 2).sum() / 3.0

    if (has_virial and "virial" in result and batch["has_v"]
            and batch["virial"].shape[1] == 9):
        vmf = batch["virial_mask"].to(dtype).unsqueeze(-1)
        nv_b = vmf.sum() if global_counts is None else global_counts[2]
        na = batch["natoms"].unsqueeze(-1)

        v_sys = torch.zeros_like(batch["virial"]).index_add(
            0, batch["struct_idx"], result["virial"])
        v_pred_pa = virial_for_loss(v_sys, spin_mode) / na
        v_ref_pa = virial_for_loss(batch["virial"], spin_mode) / na
        dv = (v_pred_pa - v_ref_pa) * vmf
        v_sse = dv.square().sum()
        n_vcomp = dv.shape[1]
        loss = loss + cur_pref_v * (v_sse / (n_vcomp * nv_b))
        if not spin_mode:
            m_lv = v_sse / n_vcomp
            # Stress RMSE (eV/A**3): convert the same diff using
            # per-frame (natoms/volume). Sign cancels under MSE.
            # clamp: masked-out frames may carry volume 0 — their
            # contribution is already zeroed by the mask factor.
            scale = (batch["natoms"]
                     / batch["volumes"].clamp(min=1e-9)).unsqueeze(-1)
            s_diff = virial_for_stress(dv, spin_mode)
            m_ls = (s_diff * scale).square().sum() / s_diff.shape[1]

    if has_mforces and batch["has_m"]:
        dm = result["mforces"] - batch["mforces"]
        m_mask = batch["mforce_mask"] & active_types[batch["atom_types"]]
        mmf = m_mask.to(dtype).unsqueeze(-1)
        nm_b = mmf.sum() if global_counts is None else global_counts[3]
        dm = dm * mmf
        loss = loss + cur_pref_m * (
            dm.square().sum()
            / (3 * nm_b.clamp_min(1.0)))

    if has_tau and batch["has_tau"]:
        t_mask = batch["tau_mask"] & active_types[batch["atom_types"]]
        tmf = t_mask.to(dtype).unsqueeze(-1)
        nt_b = tmf.sum() if global_counts is None else global_counts[4]
        dtau = (result["tau"] - batch["tau"]) * tmf
        tau_dof = 2 if spin_mode == 1 else 3
        loss = loss + cur_pref_tau * (
            dtau.square().sum()
            / (tau_dof * nt_b.clamp_min(1.0)))

    if global_counts is not None:
        loss = loss * world_size

    # Spin reports frozen-weight errors at epoch end. Only the residual and
    # its weight are needed from moving minibatches to fit the energy offset.
    zero = loss.new_zeros(())
    resid = m_resid if m_resid is not None else zero
    weight = (batch["energy_weight"] * batch["energy_mask"]).sum()
    if spin_mode:
        stats = (resid, weight)
    else:
        ec = batch["energy_mask"].sum() if m_le is not None else zero
        fc = batch["force_mask"].sum() if m_lf is not None else zero
        vc = batch["virial_mask"].sum() if m_lv is not None else zero
        stats = (m_le, m_lf, m_lv, m_ls, ec, fc, vc, resid, weight)
    return loss, torch.stack([(v if v is not None else zero).detach().double()
                              for v in stats])


@torch.no_grad()
def _batch_evaluation_sums(batch, result, spin_mode, active_types,
                           has_forces, has_virial, has_mforce, has_tau):
    """Fixed-size masked reductions; unlabelled rows never enter a sum."""
    mask = batch["energy_mask"]
    natoms = batch["natoms"]
    ref = batch.get("energy_residual", batch["energy"])
    diff = result["Etot"] / natoms - ref / natoms
    weight = batch["energy_weight"]
    energy = torch.where(mask, diff.square() * weight, 0).sum()
    residual = torch.where(mask, diff * weight, 0).sum()
    total_weight = torch.where(mask, weight, 0).sum()
    zero = diff.new_zeros(())
    force = virial = stress = magnetic = torque = zero
    nf = nv = nm = nt = zero

    if has_forces:
        fmask = batch["force_mask"]
        df = result["forces"] - batch["forces"]
        force = torch.where(fmask, df.square().mean(-1), 0).sum()
        nf = fmask.sum()

    if has_virial and "virial" in result and batch["virial"].shape[1] == 9:
        vmask = batch["virial_mask"]
        v_sys = torch.zeros_like(batch["virial"]).index_add(
            0, batch["struct_idx"], result["virial"])
        dv = (virial_for_loss(v_sys, spin_mode)
              - virial_for_loss(batch["virial"], spin_mode)) / natoms[:, None]
        ds = virial_for_stress(dv, spin_mode) * (natoms / batch["volumes"])[:, None]
        virial = torch.where(vmask, dv.square().mean(-1), 0).sum()
        stress = torch.where(vmask, ds.square().mean(-1), 0).sum()
        nv = vmask.sum()

    if has_mforce or has_tau:
        active = active_types[batch["atom_types"]]
        if has_mforce and "mforces" in result:
            mmask = batch["mforce_mask"] & active
            dm = result["mforces"] - batch["mforces"]
            magnetic = torch.where(mmask, dm.square().sum(-1) / 3, 0).sum()
            nm = mmask.sum()
        if has_tau and "tau" in result:
            tmask = batch["tau_mask"] & active
            dt = result["tau"] - batch["tau"]
            dof = 2 if spin_mode == 1 else 3
            torque = torch.where(tmask, dt.square().sum(-1) / dof, 0).sum()
            nt = tmask.sum()

    values = (energy, force, virial, stress, magnetic, torque, mask.sum(),
              nf, nv, nm, nt, residual, total_weight)
    # Match Python's double-precision cross-batch accumulation.
    if diff.device.type == "mps":
        return torch.stack([x.cpu().double() for x in values])
    return torch.stack([x.double() for x in values])


def _accumulate_true_loss_sums(data_store, batch_size, raw_model,
                               compute_props, compute_props_cached,
                               use_autograd_forces, backend,
                               has_forces, has_virial, has_mforce, has_tau,
                               dtype, dev):
    """Frozen-weight squared-error sums over the LOCAL data_store.

    Mirrors the training-epoch accumulation exactly (same masks, same
    per-sample units), but forward-only on one fixed set of weights.
    Returns structural/magnetic squared-error sums, sample counts, and the
    signed energy residual so
    callers can finish the per-sample averaging themselves — the DDP path
    all-reduces these numbers across ranks first, which makes the aggregated
    loss EXACTLY the full-dataset value (a sum of per-shard sums), identical
    to the single-GPU result. ``sum_ls`` is the stress squared-error sum in
    (eV/Å³)² (same normalisation as the train-loop accumulator).
    ``sum_e_resid`` (Σ signed per-atom energy residual) lets the caller solve
    the exact optimal energy offset b1 for these frozen weights in this same
    pass: δ = sum_e_resid / n_e, and the offset-corrected energy MSE is
    sum_le/n_e − δ².
    """
    sum_device = "cpu" if torch.device(dev).type == "mps" else dev
    totals = torch.zeros(13, dtype=torch.float64, device=sum_device)
    reduce_batch = getattr(data_store, "eval_sums", _batch_evaluation_sums)
    was_training = raw_model.training
    raw_model.eval()
    ctx = contextlib.nullcontext() if use_autograd_forces else torch.no_grad()
    try:
        with ctx:
            eval_indices = [list(range(s, min(s + batch_size, data_store.n)))
                            for s in range(0, data_store.n, batch_size)]
            def evaluate(batch, destination=totals):
                if use_autograd_forces:
                    result = compute_props(
                        batch["rij_rad"], batch["rij_ang"],
                        batch["pair_i_rad"], batch["pair_j_rad"],
                        batch["pair_i_ang"], batch["pair_j_ang"],
                        batch["atom_types"], batch["N"],
                        batch["struct_idx"], batch["num_structures"],
                        need_forces=has_forces, need_virial=has_virial,
                        backend=backend, spins=batch.get("spins"),
                        need_mforce=has_mforce, need_tau=has_tau,
                        rij_spin=batch.get("rij_spin"),
                        pi_spin=batch.get("pair_i_spin"),
                        pj_spin=batch.get("pair_j_spin"),
                        include_baseline="energy_residual" not in batch)
                else:
                    batch["need_mforce"] = has_mforce
                    batch["need_tau"] = has_tau
                    result = compute_props_cached(
                        batch, need_forces=has_forces,
                        need_virial=has_virial, backend=backend,
                        include_baseline="energy_residual" not in batch)

                destination.add_(reduce_batch(
                    batch, result, raw_model.spin_mode, raw_model.spin_dof_type_active,
                    has_forces, has_virial, has_mforce, has_tau))

            stream = getattr(data_store, "eval_graph_stream", None)
            use_gpu_res = getattr(data_store, "_gpu_resident", False)
            graph = None
            cached_eval = None
            if stream is not None and use_gpu_res:
                cache_key = (
                    id(raw_model),
                    batch_size, has_forces, has_virial, has_mforce, has_tau,
                    backend, use_autograd_forces,
                    data_store._energy_residual_t is not None,
                    id(compute_props_cached),
                )
                cached_eval = data_store._eval_graph_cache.get(cache_key)
                if cached_eval is not None:
                    graph, eval_totals, eval_indices = cached_eval
                    eval_totals.zero_()
                else:
                    # Frozen squared-error sums are invariant to batch partition/order.
                    # Snake-balance by (nrad + nat) so eval_graph activates with ~1% padding
                    # even on size-grouped datasets, and scale up eval_bs when GPU memory allows.
                    eff_bs = batch_size
                    try:
                        free_bytes, _ = torch.cuda.mem_get_info(data_store.device)
                    except Exception:
                        free_bytes = 0
                    if free_bytes >= 4 * (1 << 30):
                        for cand in (256, 128):
                            if cand > eff_bs and data_store.n >= 32 * cand:
                                eff_bs = cand
                                break
                    nb = (data_store.n + eff_bs - 1) // eff_bs
                    if nb >= 32 and hasattr(data_store, "_nrad") and hasattr(data_store, "_nat"):
                        order = np.argsort(data_store._nrad + data_store._nat, kind="mergesort")
                        bal_indices = [[] for _ in range(nb)]
                        for k, idx in enumerate(order.tolist()):
                            row, col = divmod(k, nb)
                            bal_indices[col if (row % 2 == 0) else (nb - 1 - col)].append(idx)
                    else:
                        bal_indices = [list(range(s, min(s + eff_bs, data_store.n)))
                                       for s in range(0, data_store.n, eff_bs)]
                    from .cuda_step_graph import SpinStepGraph
                    graph = SpinStepGraph.for_epoch(
                        data_store, bal_indices, raw_model.spin_cutoff[0],
                        allow_partial=True)
                    if graph is not None:
                        eval_indices = bal_indices
                        graph.configure_radial(raw_model, backend, has_forces or has_virial)
                        eval_totals = torch.zeros(13, dtype=torch.float64, device=sum_device)
                        data_store._eval_graph_cache[cache_key] = (graph, eval_totals, eval_indices)
            elif stream is not None:
                from .cuda_step_graph import SpinStepGraph
                graph = SpinStepGraph.for_epoch(
                    data_store, eval_indices, raw_model.spin_cutoff[0],
                    allow_partial=True)
                if graph is not None:
                    graph.configure_radial(raw_model, backend, has_forces or has_virial)

            if graph is None:
                for batch in iter_collated(data_store, eval_indices):
                    evaluate(batch)
            elif use_gpu_res:
                def eval_into_cached(batch):
                    evaluate(batch, eval_totals)
                with graph.stream_scope(stream):
                    for idx in eval_indices:
                        graph.run_gpu(idx, eval_into_cached)
                totals.add_(eval_totals)
            else:
                with graph.stream_scope(stream):
                    if not graph.evaluate_cached_pair(len(eval_indices), batch_size, evaluate, totals):
                        batches = iter_collated(data_store, eval_indices, layout=graph)
                        for staged in graph.frozen_batches(batches, len(eval_indices), batch_size,
                                                           data_store._retain_frozen_inputs):
                            graph.run(staged, evaluate)
    finally:
        if was_training:
            raw_model.train()

    return totals.tolist()


def _evaluate_true_loss(data_store, batch_size, raw_model,
                        compute_props, compute_props_cached,
                        use_autograd_forces, backend,
                        pref_e, pref_f, pref_v, pref_m, pref_tau, dtype, dev):
    """Weighted loss + RMSEs of the CURRENT (frozen) weights, full dataset.

    Single-GPU wrapper around ``_accumulate_true_loss_sums`` — used to
    decide whether a candidate epoch really is the best model (see the
    best-save block in the epoch loop).

    Side effect: sets the exact optimal energy offset ``b1`` for these frozen
    weights (δ = sum_e_resid / sum_e_weight) so the evaluated loss and the saved model
    agree. This is what keeps nep_best ≤ nep_final: every candidate (the final
    epoch always among them) is judged AND saved with its own exact b1.

    Returns loss and E/F/V/stress/M/tau RMSEs; energy is offset-corrected.
    """
    has_forces = data_store.has_forces and pref_f > 0
    has_virial = data_store.has_virial and pref_v > 0
    has_mforce = (raw_model.spin_descriptor is not None
                  and data_store.has_mforces and pref_m > 0)
    has_tau = (raw_model.spin_descriptor is not None
               and data_store.has_tau and pref_tau > 0)
    sums = _accumulate_true_loss_sums(
        data_store, batch_size, raw_model,
        compute_props, compute_props_cached,
        use_autograd_forces, backend, has_forces, has_virial,
        has_mforce, has_tau, dtype, dev)
    (sum_le, sum_lf, sum_lv, sum_ls, sum_lm, sum_lt,
     n_e, n_f, n_v, n_m, n_t, sum_e_resid, sum_e_weight) = sums
    # Exact optimal b1 for these frozen weights, solved from this same pass.
    delta = sum_e_resid / sum_e_weight if sum_e_weight > 0 else 0.0
    if sum_e_weight > 0:
        with torch.no_grad():
            raw_model.b1.add_(delta)
    # Subtract the improvement in weighted SSE from the fitted offset.
    mse_e = max(0.0, (sum_le - delta * sum_e_resid) / max(n_e, 1))
    mse_f = sum_lf / max(n_f, 1)
    mse_v = sum_lv / max(n_v, 1)
    mse_s = sum_ls / max(n_v, 1)
    mse_m = sum_lm / max(n_m, 1)
    mse_t = sum_lt / max(n_t, 1)
    true_loss = (pref_e * mse_e + pref_f * mse_f + pref_v * mse_v
                 + pref_m * mse_m + pref_tau * mse_t)
    return (true_loss, np.sqrt(mse_e), np.sqrt(mse_f), np.sqrt(mse_v),
            np.sqrt(mse_s), np.sqrt(mse_m), np.sqrt(mse_t))


def _evaluate_valid_loss(valid_store, batch_size, raw_model,
                         compute_props, compute_props_cached,
                         use_autograd_forces, backend,
                         pref_e, pref_f, pref_v, pref_m, pref_tau, dtype, dev):
    """Weighted loss + RMSEs of the frozen weights on the VALIDATION set.

    Unlike ``_evaluate_true_loss`` this never touches ``b1``: the energy
    offset is fitted on training data only (the analytical b1 update in the
    epoch loop) — re-fitting it on validation energies would leak validation
    information into the saved model. Energy MSE is therefore the plain
    residual mean square with the current (train-fitted) b1.

    Returns validation loss and E/F/V/stress/M/tau RMSEs.
    """
    from .constants import EV_PER_A3_TO_GPa
    has_forces = valid_store.has_forces and pref_f > 0
    has_virial = valid_store.has_virial and pref_v > 0
    has_mforce = (raw_model.spin_descriptor is not None
                  and valid_store.has_mforces and pref_m > 0)
    has_tau = (raw_model.spin_descriptor is not None
               and valid_store.has_tau and pref_tau > 0)
    sums = _accumulate_true_loss_sums(
        valid_store, batch_size, raw_model,
        compute_props, compute_props_cached,
        use_autograd_forces, backend, has_forces, has_virial,
        has_mforce, has_tau, dtype, dev)
    (sum_le, sum_lf, sum_lv, sum_ls, sum_lm, sum_lt,
     n_e, n_f, n_v, n_m, n_t, _, _) = sums
    mse_e = sum_le / max(n_e, 1)
    mse_f = sum_lf / max(n_f, 1)
    mse_v = sum_lv / max(n_v, 1)
    mse_s = sum_ls / max(n_v, 1)
    mse_m = sum_lm / max(n_m, 1)
    mse_t = sum_lt / max(n_t, 1)
    valid_loss = (pref_e * mse_e + pref_f * mse_f + pref_v * mse_v
                  + pref_m * mse_m + pref_tau * mse_t)
    return (valid_loss, np.sqrt(mse_e), np.sqrt(mse_f), np.sqrt(mse_v),
            np.sqrt(mse_s) * EV_PER_A3_TO_GPa,
            np.sqrt(mse_m), np.sqrt(mse_t))


def _quiet_compile_logs():
    """Silence torch.compile's graph-break WARNING spam.

    The analytical compute has intentional data-dependent control flow (per-type
    loops with boolean masks -> aten.nonzero, ZBL .item()) that Dynamo cannot
    trace, so it logs a graph break for each — harmless (it just falls back to
    eager for those ops), but very noisy, especially under DDP (every rank,
    every recompile). Raise the dynamo/inductor loggers to ERROR so genuine
    compile failures still surface. To see the graph breaks again, set
    logging.getLogger("torch._dynamo").setLevel(logging.WARNING).
    """
    import logging
    for name in ("torch._dynamo", "torch._inductor",
                 "torch.fx.experimental.symbolic_shapes"):
        logging.getLogger(name).setLevel(logging.ERROR)


def _clean_warning_format():
    """Show warnings as a one-line ``Category: message`` — drop the
    ``file:line:`` prefix and the source-line echo. The default formatter prints
    the triggering line of code under the message (e.g. ``model =
    NEPModel(...)`` below the redundant-q_1111 notice), which is just noise.
    """
    import warnings
    warnings.formatwarning = (
        lambda message, category, filename, lineno, line=None:
        f"{category.__name__}: {message}\n")


def _maybe_enable_tf32(dev, dtype, log):
    """TF32 tensor-core matmul — OFF by default.

    NEP's matmuls are small (the NN layer and the descriptor contraction) and
    the workload is dominated by gather/scatter/elementwise ops, so TF32 gives
    no measurable speedup here while slightly reducing float32 matmul precision.
    Opt in with ``TORCHNEP_TF32=1`` (may help on A100/H100). Either way we
    silence Inductor's "consider set_float32_matmul_precision('high')" nag. Only
    applies to float32 CUDA; float64 is never touched.
    """
    if dev.type == "cuda" and dtype == torch.float32:
        import warnings
        warnings.filterwarnings("ignore", message=".*TensorFloat32.*")
        if os.environ.get("TORCHNEP_TF32", "0") == "1":
            torch.set_float32_matmul_precision("high")
            log("  TF32 matmul: enabled (TORCHNEP_TF32=1)")


def _compile_check(dev):
    """Decide whether torch.compile can be used; never raises.

    Returns (ok: bool, msg: str). The CUDA backend (TorchInductor) lowers to
    Triton kernels, so Triton must be importable — this is the usual failure
    mode on a cluster compute node. On CPU, Inductor uses the C++ backend and
    needs no Triton. ``msg`` is a short reason when ``ok`` is False, so callers
    can log a warning and fall back to eager instead of crashing mid-training.
    """
    if not hasattr(torch, "compile"):
        return False, "torch.compile is unavailable in this PyTorch build"
    if dev.type == "cuda":
        import importlib.util
        if importlib.util.find_spec("triton") is None:
            return False, ("Triton not found (the CUDA TorchInductor backend "
                           "needs it) — install triton, or set "
                           "use_compile=False to silence this")
    else:
        # CPU Inductor generates and builds C++ — needs a compiler.
        import shutil
        if not any(shutil.which(c) for c in ("g++", "clang++", "c++")):
            return False, ("no C++ compiler found (the CPU TorchInductor "
                           "backend needs one) — falling back to eager")
    return True, ""


# ---------------------------------------------------------------------------
# Unified training entry point (single GPU or torchrun DDP)
# ---------------------------------------------------------------------------


def train_nep(
    config_file: str,
    data_file: str,
    output_dir: str = ".",
    device: str = None,
    precision: str = "float32",
    use_autograd_forces: bool = False,
    use_swa: bool = False,
    swa_start: int = None,
    use_compile: bool = None,
    print_interval: int = 1,
    restart: bool = True,
    checkpoint_interval: int = 100,
    prediction_interval: int = 100,
    finetune_from: str = None,
    resume_from: str = None,
    recompute_q_scaler: bool = False,
    slim_types: bool = False,
    energy_key: str = "energy",
    use_gpumd_qscaler: Optional[bool] = None,
    run_seed: int = None,
    valid_file: str = None,
    valid_ratio: float = None,
    valid_strategy: str = "stratified",
    response_file: str = None,
):
    """Train a NEP model on a single device (GPU / CPU / MPS).

    Hyperparameters (epoch / batch / lr / lambda_e,f,v / stage2* / …) come
    from ``config_file`` only. See README for the full nep.in reference.

    Launch:  python run_train.py

    Parameters
    ----------
    config_file, data_file, output_dir : paths.
    response_file : optional path for Stage 2 response data. Defaults to
        response.xyz beside data_file when response loss is enabled.
    device : "cuda" | "cpu" | "mps" — auto-detected if omitted.
    precision : "float32" (default) or "float64".
    use_autograd_forces : True -> autograd-through-rij forces (slower, gold
        standard); False (default) -> analytical chain rule. O/C spin models
        automatically select the full autograd E/F/V/MF/Tau path.
    use_swa : True -> maintain an averaged model during stage 2 and save it
        as ``nep_average.txt`` at the end.
    swa_start : first epoch included in the SWA average (default: the
        last 100 epochs). Averaging all of stage 2 degrades energies.
    use_compile : None (default) = auto — compile on GPU, eager on
        CPU; True/False force it. Missing Triton (GPU) or C++
        toolchain (CPU) degrades to eager with a log note.
        epoch after a one-time first-epoch compilation cost; needs Triton, which
        ships with the CUDA PyTorch build). With autograd forces the
        first-order gradient is materialized via make_fx and compiled too.
    print_interval : log a line to screen every N epochs (all epochs still
        land in output.log).
    restart : on fresh output_dir, write new log; otherwise resume from
        checkpoint.pt if present.
    checkpoint_interval : save checkpoint.pt every N epochs.
    prediction_interval : every N epochs, run predict_from_store with the
        current-epoch weights and overwrite {energy,force,virial}_train.out
        in output_dir — lets you watch the parity-plot converge live.
        Set to 0 or a negative value to disable.
    finetune_from : path to an existing .pt or nep.txt to load weights from
        (weights only — a NEW training starts from them: epoch 1, nep.in lr,
        fresh optimizer). The q_scaler stored with the weights is kept.
    resume_from : path to a checkpoint (.pt) to CONTINUE from — restores
        model, optimizer (incl. lr), scheduler, epoch and best losses, so
        the run picks up exactly where that checkpoint left off. Use
        ``checkpoint_stage1.pt`` to redo stage 2 with edited stage2_*
        settings. Mutually exclusive with finetune_from; takes precedence
        over the automatic checkpoint.pt pickup.
    recompute_q_scaler : only with finetune_from. Default False — the
        q_scaler stored with the loaded weights is kept (it is part of the
        potential they were trained as). True recomputes it from the new
        dataset, which rescales the NN inputs: the loaded model starts off
        wrong and must re-adapt (see bench_test/restart_rework/t8).
    slim_types : drop element types not present in data_file before training.
    energy_key : name of the comment-line tag read as the reference energy
        (default ``"energy"``). Set to ``"atomization_energy"`` to train
        against atomization energies instead of totals.
    use_gpumd_qscaler : When None, use the nep.in setting (default False).
        False computes the scaler from the model's actual coefficients.
        True uses GPUMD's fixed descriptor reference for Spin. For ordinary NEP, True
        uses all-one reference coefficients and uniform(-1, 1) initialization
        for fresh training.
        Fine-tuning keeps the source scaler unless recompute_q_scaler=True.
    run_seed : master RNG seed for this run. None (default) -> a fresh random
        seed each run, so repeated runs differ (independent weight init AND
        per-epoch batch shuffle) — the stochastic-testing behaviour. Pass an
        int to make a run fully reproducible: the same seed reproduces both
        the initial weights and the batch ordering bit-for-bit. The seed is
        saved into checkpoint.pt and restored on resume, so a resumed run
        continues along the very same shuffle stream regardless of what seed
        (or None) is passed at resume time.
    valid_file : path to a validation .xyz. Evaluated (frozen weights, full
        set) every epoch: nep_best is the epoch with the lowest validation
        loss and the plateau LR scheduler steps on the validation loss —
        both anti-overfitting. Writes GPUMD-style *_test.out files.
    valid_ratio : alternative to valid_file — hold out this fraction of
        data_file (e.g. 0.1) as the validation set. The split is drawn from
        run_seed, so it is reproducible for a given seed and is preserved
        exactly on resume (the checkpoint's seed wins). Mutually exclusive
        with valid_file.
    """
    _clean_warning_format()
    _default_alloc_conf()

    if parse_nep_in(config_file).get("response_refine", False):
        from .response_refine import refine_response
        if (resume_from or recompute_q_scaler or slim_types or valid_ratio
                or precision != "float64" or not finetune_from):
            raise ValueError("response_refine requires finetune_from nep.txt and float64; "
                             "no resume, scaler recomputation, type slimming or random split")
        return refine_response(config_file, data_file, finetune_from,
                               output_dir=output_dir, device=device,
                               valid_file=valid_file, energy_key=energy_key,
                               response_file=response_file)

    # ---- Device ----------------------------------------------------------
    if device is None:
        device = _default_device()
    dev = torch.device(device)
    dtype = torch.float32 if precision == "float32" else torch.float64

    # ---- Logging ---------------------------------------------------------
    os.makedirs(output_dir, exist_ok=True)
    _out_log_file = open(os.path.join(output_dir, "output.log"),
                         "a" if restart else "w")

    def _log(msg=""):
        # flush=True so sbatch / piped stdout doesn't block-buffer log lines
        # (default block buffering hides progress between long-running steps)
        print(msg, flush=True)
        _out_log_file.write(msg + "\n")
        _out_log_file.flush()

    # ---- Banner ----------------------------------------------------------
    total_t0 = time.time()
    _log(_BANNER.rstrip())
    _log(f"   torchnep  v{__version__}   author: {_AUTHOR}")
    _log(f"   {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    _log("")
    for line in _backend_info(dev):
        _log(line)
    _log(f"Precision: {precision}")
    _maybe_enable_tf32(dev, dtype, _log)
    _log("")

    # ---- Config (all hyperparameters from nep.in) -----------------------
    orig_config = parse_nep_in(config_file)
    if use_gpumd_qscaler is None:
        use_gpumd_qscaler = orig_config["use_gpumd_qscaler"]
    for line in format_config_summary(orig_config):
        _log(line)
    _log("")
    config = orig_config
    # Training schedule + loss weights
    num_epochs         = config["num_epochs"]
    batch_size         = config["batch_size"]
    eval_batch_size    = config["eval_batch_size"]
    lr                 = config["lr"]
    stop_lr            = config["stop_lr"]
    scheduler_patience = config["scheduler_patience"]
    early_stop         = int(config.get("early_stop", 0))  # 0 = off
    scheduler_factor   = config["scheduler_factor"]
    lr_scheduler_mode  = config["lr_scheduler"]     # "plateau" | "step"
    max_grad_norm      = config["max_grad_norm"]
    pref_e             = config["lambda_e"]
    pref_f             = config["lambda_f"]
    pref_v             = config["lambda_v"]
    pref_m             = config["lambda_m"]
    pref_tau           = config["lambda_tau"]
    # Optional stage-2 block
    stage2             = config["stage2"]
    start_stage2       = config.get("start_stage2")  # may be None -> auto 0.5*num_epochs
    stage2_lr          = config["stage2_lr"]
    stage2_pref_e      = config["stage2_pref_e"]
    stage2_pref_f      = config["stage2_pref_f"]
    stage2_pref_v      = config["stage2_pref_v"]
    stage2_pref_m      = config["stage2_pref_m"]
    stage2_pref_tau    = config["stage2_pref_tau"]
    # Stage 2 can have its own decay schedule (default: same as stage 1).
    # Use this when the two stages span different LR ranges — e.g. stage 1
    # 1e-2 -> 1e-3 (factor 0.794, 10 decays) vs stage 2 1e-3 -> 1e-5
    # (factor 0.631, 10 decays).
    stage2_scheduler_patience = config.get("stage2_scheduler_patience",
                                           scheduler_patience)
    stage2_scheduler_factor   = config.get("stage2_scheduler_factor",
                                           scheduler_factor)

    # ---- Resume target + master RNG seed (BEFORE data loading) ------------
    # The seed must be settled before the data section because the validation
    # split (valid_ratio) is drawn from it — and on resume the checkpoint's
    # saved seed must win, or the resumed run would carve out a DIFFERENT
    # validation subset and leak old validation frames into training. Only
    # the seed is peeked here; the full checkpoint load happens later, after
    # model/optimizer construction.
    ckpt_path = os.path.join(output_dir, "checkpoint.pt")
    if resume_from is not None and finetune_from is not None:
        raise ValueError("resume_from and finetune_from are mutually "
                         "exclusive: resume_from continues a run, "
                         "finetune_from starts a new one from weights")
    resume_ckpt = None
    if resume_from is not None:
        if not os.path.exists(resume_from):
            raise FileNotFoundError(f"resume_from: {resume_from} not found")
        resume_ckpt = resume_from
    elif restart and os.path.exists(ckpt_path) and finetune_from is None:
        resume_ckpt = ckpt_path
    resume_signature = None
    if resume_ckpt is not None:
        run_seed, resume_signature = _read_resume_metadata(resume_ckpt)
    if run_seed is None:
        import random
        run_seed = random.randrange(1, 2**31 - 1)

    # ---- Data ------------------------------------------------------------
    _log("Data")
    _log("----")
    # Hash the exact input bytes before parsing them. If the file changes
    # after this point, the saved lineage remains tied to the pre-read
    # snapshot and a later resume will fail rather than bless new contents.
    initial_data_lineage = build_data_lineage(
        data_file, valid_file, valid_ratio, energy_key,
        config.get("lambda_spin_response", 0.0), response_file=response_file,
        soc_rotation_weight=config.get("lambda_soc_rotation", 0.0),
        soc_rotation_file=config.get("soc_rotation_file", ""))
    frames = read_xyz(data_file, energy_key=energy_key, spin_mode=config.get("spin_mode", 0))
    _log(f"  read {len(frames)} structures from {data_file} "
         f"(energy label: {energy_key})")

    # ---- Validation set ----------------------------------------------------
    # valid_file: separate .xyz. valid_ratio: hold out a random fraction of
    # data_file, drawn from run_seed via a dedicated generator (the global
    # torch RNG is untouched, so weight init matches a no-valid run). Sorted
    # indices keep the *_test.out rows in input-xyz order.
    if valid_file is not None and valid_ratio is not None:
        raise ValueError("valid_file and valid_ratio are mutually exclusive")
    valid_frames = None
    if valid_file is not None:
        if os.path.samefile(data_file, valid_file):
            raise ValueError("valid_file must not be the training data file")
        valid_frames = read_xyz(valid_file, energy_key=energy_key, spin_mode=config.get("spin_mode", 0))
        _log(f"  read {len(valid_frames)} validation structures "
             f"from {valid_file}")
    elif valid_ratio is not None:
        if not 0.0 < valid_ratio < 1.0:
            raise ValueError(f"valid_ratio must be in (0, 1), "
                             f"got {valid_ratio}")
        has_response_groups = any(
            "response_group" in f or "response_profile" in f for f in frames)
        if config.get("spin_mode", 0) == 1 and has_response_groups:
            val_idx = grouped_validation_indices(frames, valid_ratio, run_seed)
            record_response_split(initial_data_lineage, val_idx)
            val_set = set(val_idx)
            train_idx = [i for i in range(len(frames)) if i not in val_set]
            _log(f"  valid_ratio={valid_ratio}: held out {len(val_idx)} "
                 f"frames, {len(train_idx)} remain for training "
                 f"(whole response groups/profiles, split drawn from run_seed)")
        elif valid_strategy == "stratified":
            metas = [(f["natoms"], f["species"]) for f in frames]
            train_idx, val_idx, st = stratified_split_indices(
                metas, valid_ratio, run_seed)
            _log(f"  valid_ratio={valid_ratio} (stratified by composition x "
                 f"cell size): {st['n_strata']} strata; "
                 f"{st['n_tiny_frames']} tiny-cell (<=4 atoms) frames and "
                 f"{st['n_rare_frames']} rare-stratum frames kept fully in "
                 f"training; held out {len(val_idx)} frames, "
                 f"{len(train_idx)} remain (split drawn from run_seed)")
            if st.get("fallback") == "random":
                _log("  stratified split starved the validation set "
                     "(dataset is dominated by tiny/rare strata) — fell "
                     "back to a random split with the same seed")
        elif valid_strategy == "random":
            train_idx, val_idx = valid_split_indices(len(frames), valid_ratio,
                                                     run_seed)
            _log(f"  valid_ratio={valid_ratio}: held out {len(val_idx)} "
                 f"frames for validation, {len(train_idx)} remain for "
                 f"training (split drawn from run_seed)")
        else:
            raise ValueError(f"unknown valid_strategy: {valid_strategy!r}")
        valid_frames = [frames[i] for i in val_idx]
        frames = [frames[i] for i in train_idx]

    if config.get("spin_mode", 0):
        validate_spin_frames(frames, "training")
        if valid_frames is not None:
            validate_spin_frames(valid_frames, "validation")
    if valid_file is not None:
        validate_response_group_disjoint(frames, valid_frames)

    response_loss_weight = float(config.get("lambda_spin_response", 0.0))
    response_frames, valid_response_frames = load_response_dataset(
        config, data_file, valid_frames, energy_key, response_file=response_file)
    response_enabled = check_response_training(
        config, response_frames, valid_response_frames, valid_frames is not None, _log)
    soc_rot_weight = float(config.get("lambda_soc_rotation", 0.0))
    soc_deadzone_ev = float(config.get("soc_deadzone_mev", 0.2)) * 1e-3
    soc_rot_every = validate_soc_rotation_every(config.get("soc_rotation_every", 1))
    soc_rotation_frames = load_soc_rotation_dataset(
        config, energy_key=energy_key, config_file=config_file)

    # Single-GPU: per-epoch shuffle is done at iteration time via
    # torch.randperm(n_structs). We deliberately do NOT pre-sort by natoms
    # — natoms-homogeneous minibatches are biased gradient estimates and
    # converge significantly worse than i.i.d. shuffled minibatches (and
    # torch.compile dislikes the wider spread of input shapes that sorting
    # produces).
    n_structs = len(frames)
    if resume_ckpt is None:
        orig_config = config = resolve_training_spin_walls(config, frames, _log)

    # slim_types: detect which element types actually appear in the data and
    # narrow config before building neighbor lists / data store / model.
    # This makes the entire training run faster, not just the output file.
    _slim_keep = None  # None = no slimming; list = types to keep
    if slim_types:
        seen_species = set(s for f in frames for s in f["species"])
        if valid_frames is not None:
            seen_species |= set(s for f in valid_frames
                                for s in f["species"])
        if soc_rotation_frames:
            seen_species |= set(s for f in soc_rotation_frames
                                for s in f["species"])
        keep = [t for t in orig_config["type_names"] if t in seen_species]
        removed = [t for t in orig_config["type_names"] if t not in keep]
        if removed:
            _slim_keep = keep
            config = slim_type_config(orig_config, keep)
            _log(f"  slim_types: {orig_config['type_names']} -> {keep} "
                 f"(removing: {removed})")
        else:
            _log("  slim_types: all types present in data, nothing to remove")

    if resume_ckpt is not None:
        config = resolve_training_spin_walls(config, frames, _log, signature=resume_signature)

    t0 = time.time()
    np_dtype = np.float64 if precision == "float64" else np.float32
    structures = preprocess_structures(frames, config, np_dtype)
    response_structures = (
        preprocess_structures(response_frames, config, np_dtype)
        if response_enabled else None
    )
    soc_rot_structures = (
        preprocess_structures(soc_rotation_frames, config, np_dtype)
        if soc_rotation_frames else None
    )
    del soc_rotation_frames
    _log(f"  built neighbor lists in {time.time() - t0:.1f}s")

    max_NN_rad, max_NN_ang = compute_max_neighbors(structures)
    energy_baseline_values = (
        fit_energy_baseline_frames(frames, config["type_names"])
        if resume_ckpt is None and (finetune_from is None or not config.get("spin_mode"))
        else None)

    t0 = time.time()
    data_store = StreamDataStore(structures, dev, dtype, config=config)
    del structures
    response_store = (
        StreamDataStore(response_structures, dev, dtype, config=config)
        if response_structures is not None else None
    )
    del response_structures
    configure_response_store(response_store, config)
    soc_rot_store = (
        StreamDataStore(soc_rot_structures, dev, dtype, config=config)
        if soc_rot_structures is not None else None
    )
    del soc_rot_structures
    if soc_rot_store is not None:
        _log(f"  SO(3) rotation whitelist: {soc_rot_store.n} frames "
             f"(lambda={soc_rot_weight:g}, deadzone={config['soc_deadzone_mev']:g} meV/atom, "
             f"every={soc_rot_every})")
    if dev.type == "cuda":
        torch.cuda.synchronize()
    _log(f"  data store ready: dataset in host memory, batches streamed "
         f"to {dev} ({time.time() - t0:.1f}s)")
    _log(f"  coverage: {data_store.n_energy} E / "
         f"{data_store.n_forces} F / {data_store.n_virial} V"
         + (f" / {data_store.n_mforces} M / {data_store.n_tau} T"
            if config.get("spin_mode", 0) else ""))

    valid_store = None
    valid_response_store = None
    if valid_frames is not None:
        t0 = time.time()
        structures_v = preprocess_structures(valid_frames, config, np_dtype)
        # nep.txt records max neighbor counts for MD buffer sizing — cover
        # the validation frames too (in ratio mode they came from data_file,
        # so this matches what a no-valid run would have written).
        vNN_rad, vNN_ang = compute_max_neighbors(structures_v)
        max_NN_rad = max(max_NN_rad, vNN_rad)
        max_NN_ang = max(max_NN_ang, vNN_ang)
        valid_store = StreamDataStore(structures_v, dev, dtype, config=config)
        if valid_response_frames:
            response_structures_v = preprocess_structures(
                valid_response_frames, config, np_dtype)
            valid_response_store = StreamDataStore(
                response_structures_v, dev, dtype, config=config)
            del response_structures_v
            configure_response_store(valid_response_store, config)
        del structures_v, valid_frames
        _log(f"  validation set ready in {time.time() - t0:.1f}s — "
             f"coverage: {valid_store.n_energy} E / "
             f"{valid_store.n_forces} F / {valid_store.n_virial} V"
             + (f" / {valid_store.n_mforces} M / {valid_store.n_tau} T"
                if config.get("spin_mode", 0) else ""))
    _log("")

    # ---- Master RNG seed -------------------------------------------------
    # Seed the global torch RNG BEFORE model construction so both the NN weight
    # init (model.py nn.init.*) and the descriptor-coeff re-init below draw
    # deterministically from it. A given run_seed therefore fixes the initial
    # weights; the same seed also drives the per-epoch shuffle (see the loop).
    # The seed itself was settled before data loading (checkpoint's seed on
    # resume, user int, or a fresh random draw) — see the resume/seed block.
    torch.manual_seed(run_seed)


    # ---- Model -----------------------------------------------------------
    _log("Model")
    _log("-----")
    _log(f"  run_seed: {run_seed}")
    model = NEPModel(config).to(dtype).to(dev)
    if energy_baseline_values is not None and finetune_from is None:
        model.set_energy_baseline(torch.as_tensor(
            energy_baseline_values, dtype=dtype, device=dev))

    # use_gpumd_qscaler: reproduce GPUMD's init for fresh training. GPUMD (SNES
    # mu init, snes.cu initialize_mu_and_sigma) draws every GPUMD parameter
    # uniform(-1, 1) — both the descriptor coefficients and the NN weights — so
    # to stay consistent we re-init both here, paired with the c=1 q_scaler
    # computed below. Re-initialising the descriptor coeffs alone would leave the
    # NN at torch's small-variance init, whose shallow binding landscape does not
    # match the one GPUMD's models inherit from their large init. Skipped under
    # finetune_from, where the loaded trained parameters must be kept.
    if use_gpumd_qscaler and not model.spin_mode and finetune_from is None:
        gpumd_init_parameters(model)
        _log("  use_gpumd_qscaler: descriptor coeffs + NN weights re-init "
             "uniform(-1,1), q_scaler will use c=1 (GPUMD-consistent)")

    # b1 (global energy offset) is determined analytically each epoch, not by
    # gradient descent (see recompute_b1_shift) — exclude it from the optimizer.
    model.b1.requires_grad_(False)
    trainable_named = [(n, p) for n, p in model.named_parameters()
                       if n != "b1" and p.requires_grad]
    trainable_params = [p for _, p in trainable_named]
    # Number of trainable variables — the divisor GPUMD uses to turn the raw
    # L1/L2 sums into a mean(|w|) and RMS(w) (see the reg block in the epoch
    # loop). GPUMD's number_of_variables also counts the single global energy
    # shift (our b1), which we train analytically; the 1-param difference is
    # negligible against the thousands of weights here.
    if finetune_from is not None:
        # Load pre-trained weights; skip random b1 init from mean_epa.
        # The stored q_scaler is part of the loaded model and is KEPT (see
        # the q_scaler block below) — recomputing it on the new dataset
        # would rescale the NN inputs the weights were trained against.
        ft_path = finetune_from

        if _slim_keep is not None:
            # Load full pre-trained model (orig arch), then slim to current config
            full_model = NEPModel(orig_config).to(dtype).to(dev)
            _load_finetune_weights(full_model, ft_path, dev)
            slimmed = slim_model(full_model, config["type_names"])
            model.load_state_dict(slimmed.state_dict())
            del full_model, slimmed
            _log(f"  fine-tuning from {ft_path}  "
                 f"[{orig_config['num_types']} -> {config['num_types']} types]")
        else:
            _load_finetune_weights(model, ft_path, dev)
            _log(f"  fine-tuning from {ft_path}")
        _log(f"  {sum(p.numel() for p in model.parameters())} parameters, "
             f"dim={model.dim}, b1={model.b1.item():.4f}")
    else:
        baseline_np = (
            model.energy_baseline.detach().cpu().numpy()
            if model.energy_baseline is not None
            else np.zeros(model.num_types, dtype=np.float64)
        )
        energy_per_atom = [
            (data_store.energy[i] - float(
                data_store.type_counts[i] @ baseline_np))
            / data_store.natoms[i]
            for i in range(data_store.n)
            if data_store.has_energy_flag[i]
        ]
        weight = data_store.energy_weights[data_store.has_energy_flag]
        mean_epa = np.dot(energy_per_atom, weight) / weight.sum() if weight.any() else 0.0
        with torch.no_grad():
            model.b1.fill_(-mean_epa)
        _log(f"  {sum(p.numel() for p in model.parameters())} parameters, "
             f"dim={model.dim}, b1 init={model.b1.item():.4f}")

    # Decide whether torch.compile will actually run BEFORE resolving the
    # backend — the backend choice depends on it. Ordinary models compile
    # the analytical core or the materialized autograd force graph.
    # use_compile=None means AUTO: attempt compilation on GPU,
    # stay eager on CPU (C++ Inductor warmup outweighs the gain for
    # typical CPU-sized runs). Explicit True/False always wins; every
    # failed capability check degrades to eager with a log line instead
    # of raising.
    if use_compile is None:
        use_compile = dev.type in ("cuda", "xpu")
    compile_on = False
    compile_msg = None
    if use_compile:
        ok, msg = _compile_check(dev)
        if not ok:
            compile_msg = f"  torch.compile: disabled — {msg}"
        elif use_autograd_forces and model.spin_descriptor is not None:
            # CompiledAutogradForce currently handles ordinary NEP inputs only.
            compile_msg = ("  torch.compile: disabled for spin/ragged "
                           "autograd inputs")
        elif use_autograd_forces:
            # The nested create_graph=True double backward cannot be lowered
            # directly, but the make_fx route (materialize the first-order
            # gradient as ordinary FX ops, then compile) can — see
            # torchnep/compiled_autograd.py.
            compile_on = True
            compile_msg = ("  torch.compile: enabled (autograd forces via "
                           "make_fx-materialized gradient)")
        else:
            compile_on = True
            method = "analytical compute method"
            compile_msg = f"  torch.compile: enabled ({method})"

    # Backends are chosen automatically: ``backend`` is the eager choice
    # (q_scaler / eval passes), ``train_backend`` adds the use_compile rule
    # (mulsum under compile). See ops.resolve_backend for the policy and the
    # MI250X/V100/A2000 benchmarks behind it.
    from .ops import resolve_backend as _resolve_backend
    backend = _resolve_backend("auto", num_types=model.num_types,
                               device_type=dev.type)
    train_backend = _resolve_backend("auto", num_types=model.num_types,
                                     use_compile=compile_on,
                                     device_type=dev.type)
    force_str = "autograd" if use_autograd_forces else "analytical"
    _log(f"  backend: {train_backend}, forces: {force_str}")

    if finetune_from is not None and not recompute_q_scaler:
        # The q_scaler is part of the potential definition: the loaded NN
        # weights were trained against it. Keep it; recomputing from the
        # new data (with the loaded, trained c-params) would rescale every
        # descriptor component and wreck the loaded model.
        _log("  q_scaler: kept from finetune source (not recomputed)")
    else:
        if finetune_from is not None:
            _log("  q_scaler: RECOMPUTED from the new dataset "
                 "(recompute_q_scaler=True) — the loaded weights will "
                 "see rescaled descriptors and must re-adapt")
        if use_gpumd_qscaler and model.spin_mode:
            _log("  use_gpumd_qscaler: using the GPUMD c516 Spin reference")
        elif model.spin_mode:
            _log("  use_gpumd_qscaler: disabled; using the model's descriptor coefficients")
        t0 = time.time()
        # The q-scaler pass uses the training batch size so its transient
        # GPU footprint stays batch-bound (min/max over the dataset is
        # chunking-invariant, so the result is unchanged).
        q_stats = compute_q_scaler(
            model, data_store, backend=backend, batch_size=batch_size,
            gpumd_init=use_gpumd_qscaler,
            return_rms=model.spin_mode == 1,
        )
        model.set_q_scaler(*q_stats, soc_qscaler_cap=config["soc_qscaler_cap"])
        if dev.type == "cuda":
            torch.cuda.synchronize()
        _log(f"  q_scaler in {time.time() - t0:.1f}s")

    if (finetune_from is None and resume_ckpt is None
            and model.spin_descriptor is not None and config["soc_init_scale"] < 1.0):
        model.spin_descriptor.apply_soc_init_scale(config["soc_init_scale"])
        _log(f"  soc_init_scale: {config['soc_init_scale']:g} "
             f"({int(model.spin_descriptor.soc_path_mask.sum())} SOC paths)")

    if finetune_from is not None and not model.spin_mode:
        align_finetune_energy_reference(model, data_store, energy_baseline_values,
                                       batch_size, backend)
        _log("  energy_reference: aligned to the target training set")

    raw_model = model._orig_mod if hasattr(model, "_orig_mod") else model

    # torch.compile: compile the bound compute METHOD, not the module — the
    # training loop calls compute_properties_cached directly (not forward()), so
    # compiling the module would be a no-op. Compiling the bound method shares
    # parameters with raw_model. dynamic=True avoids a recompile per batch shape.
    compute_props = raw_model.compute_properties
    compute_props_cached = raw_model.compute_properties_cached
    if compile_on:
        _quiet_compile_logs()
        if use_autograd_forces:
            from .compiled_autograd import CompiledAutogradForce
            compute_props = CompiledAutogradForce(raw_model).compute_properties
        else:
            # Compile the branch-free core only — ZBL and result assembly
            # stay eager in the wrapper. Compiling the whole method instead
            # leaves 3 graph breaks (per-type masks + ZBL autograd.grad) and
            # ~2.7x the kernel launches.
            from .compiled_autograd import compile_cached_properties
            compute_props_cached = compile_cached_properties(raw_model)
            # Fuse the per-batch basis kernels too — same numerical status
            # as the compiled compute (~1e-7 Inductor deviations).
            data_store.compile_basis()
            if valid_store is not None:
                valid_store.compile_basis()
    if compile_msg is not None:
        _log(compile_msg)

    weight_decay = config["weight_decay"]
    weight_decay_soc = config["weight_decay_soc"]
    optimizer = _make_optimizer(
        trainable_named, lr, weight_decay, force_adamw=(weight_decay_soc > 0.0))
    extra_wd_map = raw_model.soc_extra_weight_decay_map(weight_decay, weight_decay_soc)
    extra_wd_entries = list(extra_wd_map.items())

    configure_joint_update(optimizer, config)
    if config["joint_rank4"]:
        _log("  joint_rank4: joint Adam displacement, rank 4, refresh <=24 steps")

    if stage2 and start_stage2 is None:
        start_stage2 = max(1, int(num_epochs * 0.5))
    if stage2 and not 1 <= start_stage2 <= num_epochs:
        raise ValueError(
            "start_stage2 must lie within the training run: "
            f"1 <= {start_stage2} <= {num_epochs}")
    schedule_state = {
        "stage2_start": start_stage2 if stage2 else None,
        "use_swa": bool(stage2 and use_swa),
    }

    # SWA window: average only the tail of the run (default: the last 100
    # epochs). Averaging the whole of stage 2 drags the energy back toward
    # mid-descent weights (E converges late); the tail is a converged
    # cloud, so averaging there is pure noise reduction.
    if swa_start is None:
        swa_start = max(1, num_epochs - 99)

    lr_scheduler = _make_lr_scheduler(
        optimizer, lr_scheduler_mode, scheduler_factor,
        scheduler_patience, stop_lr)

    def _loss_fn(pred, ref):
        return torch.mean((pred - ref) ** 2)

    swa_model = None
    stage2_scheduler = None
    if stage2:
        stage2_scheduler = _make_lr_scheduler(
            optimizer, lr_scheduler_mode, stage2_scheduler_factor,
            stage2_scheduler_patience, stop_lr)
        if use_swa:
            swa_model = AveragedModel(raw_model)

    # Snapshot of current loss weights — saved in checkpoint so a restart can
    # detect that the user edited nep.in and reset best_loss (otherwise the
    # old-scale best_loss would keep the new run from ever saving a new best).
    cur_loss_weights = {
        "lambda_e": pref_e, "lambda_f": pref_f, "lambda_v": pref_v,
        "lambda_m": pref_m, "lambda_tau": pref_tau,
        "stage2_pref_e": stage2_pref_e, "stage2_pref_f": stage2_pref_f,
        "stage2_pref_v": stage2_pref_v, "stage2_pref_m": stage2_pref_m,
        "stage2_pref_tau": stage2_pref_tau,
        "lr_scheduler_mode": lr_scheduler_mode,
        "scheduler_factor": scheduler_factor,
        "scheduler_patience": scheduler_patience,
        "stage2_scheduler_factor": stage2_scheduler_factor,
        "stage2_scheduler_patience": stage2_scheduler_patience,
        "stop_lr": stop_lr,
        **response_checkpoint_fields(config, response_enabled, response_loss_weight),
    }
    if raw_model.spin_mode == 1:
        cur_loss_weights["virial_components"] = 9
    if soc_rot_weight > 0.0:
        cur_loss_weights["lambda_soc_rotation"] = soc_rot_weight
        cur_loss_weights["soc_deadzone_mev"] = config["soc_deadzone_mev"]
        if soc_rot_every != 1:
            cur_loss_weights["soc_rotation_every"] = soc_rot_every

    # resume_ckpt / ckpt_path were resolved before data loading (the seed
    # peek); here the full training state is actually restored.
    start_epoch = 1
    best_loss = float("inf")
    best_true_loss = float("inf")
    best_valid_loss = float("inf")
    cur_valid_info = initial_data_lineage
    if valid_strategy != "random":
        cur_valid_info["valid_strategy"] = valid_strategy
    stage2_lr_applied = False  # tracks whether stage2 lr/reset has fired yet
    resume_early_stop_state = None
    if resume_ckpt is not None:
        info = _load_checkpoint(
            resume_ckpt, model, optimizer, swa_model, dev)
        # load_state_dict restores the checkpoint's param_groups, which
        # would silently zero a newly requested weight_decay — reapply it.
        if weight_decay > 0 or weight_decay_soc > 0:
            for _g in optimizer.param_groups:
                _g["weight_decay"] = weight_decay
        start_epoch = info["epoch"] + 1
        best_loss = info["best_loss"]
        best_true_loss = info["best_true_loss"]
        best_valid_loss = info["best_valid_loss"]
        # A checkpoint already in stage 2 pins the EFFECTIVE stage-2 start —
        # possibly earlier than nep.in's, when a stage-1 early stop jumped
        # ahead of schedule. Stage-1 checkpoints defer to nep.in (so the
        # redo-stage-2-with-edited-settings flow keeps working).
        if stage2 and info["in_stage2"] and info.get("start_stage2") is not None:
            start_stage2 = info["start_stage2"]
        saved_valid_info = info["valid_info"]
        validate_resume_data_lineage(saved_valid_info, cur_valid_info)
        saved_schedule = info["schedule_state"]
        saved_stage2_start = saved_schedule["stage2_start"]
        saved_use_swa = saved_schedule["use_swa"]
        if info["in_stage2"]:
            if (not stage2
                    or saved_stage2_start != schedule_state["stage2_start"]):
                raise ValueError(
                    "a Stage-2 checkpoint must resume with the same "
                    "stage2/start_stage2 schedule")
            if saved_use_swa != schedule_state["use_swa"]:
                raise ValueError(
                    "a Stage-2 checkpoint must resume with the same "
                    "use_swa setting")
            if saved_use_swa and not info["has_swa_state"]:
                raise ValueError(
                    "Stage-2 checkpoint declares SWA but has no swa_state")
        elif stage2 and start_stage2 < start_epoch:
            raise ValueError(
                "start_stage2 is earlier than the resumed epoch; resume "
                "from checkpoint_stage1.pt or choose a future boundary")
        if info["best_model_text"] is not None:
            with open(os.path.join(output_dir, "nep_best.txt"), "w") as stream:
                stream.write(info["best_model_text"])
        elif np.isfinite(best_loss):
            raise ValueError(
                "checkpoint is missing its saved best model")
        resume_early_stop_state = info["early_stop_state"]
        _log(f"Resumed from {resume_ckpt}: epoch {start_epoch - 1}, "
             f"best_loss={best_loss:.4e}, run_seed={run_seed}")
        # Resume = exact continuation: lr (and the whole optimizer state)
        # comes from the checkpoint moment. nep.in's lr only applies to
        # fresh runs / finetunes — and stage2_lr at a fresh stage-2 entry.
        _log(f"  lr taken from checkpoint: "
             f"{optimizer.param_groups[0]['lr']:.2e} "
             f"(nep.in lr is not applied on resume)")
        saved_loss_weights = info["loss_weights"]
        training_config_changed = saved_loss_weights != cur_loss_weights
        if training_config_changed:
            _log("Loss weights changed since checkpoint was saved — "
                 "resetting best losses so the new scale can establish "
                 "a new best.")
            _log(f"  saved:   {saved_loss_weights}")
            _log(f"  current: {cur_loss_weights}")
            best_loss = float("inf")
            best_true_loss = float("inf")
            best_valid_loss = float("inf")
            resume_early_stop_state = None
            lr_scheduler = _make_lr_scheduler(
                optimizer, lr_scheduler_mode, scheduler_factor,
                scheduler_patience, stop_lr)
            if stage2:
                stage2_scheduler = _make_lr_scheduler(
                    optimizer, lr_scheduler_mode, stage2_scheduler_factor,
                    stage2_scheduler_patience, stop_lr)
            if info["in_stage2"] and swa_model is not None:
                swa_model = AveragedModel(raw_model)
                _log("  SWA accumulator reset for the new objective/config")
            _log("  scheduler state reset for the new objective/config")
        else:
            _restore_scheduler_state(
                info, lr_scheduler, stage2_scheduler,
            )

    data_store.set_energy_reference(raw_model.energy_baseline)
    if valid_store is not None:
        valid_store.set_energy_reference(raw_model.energy_baseline)

    n_structs = data_store.n
    # has_forces / has_virial are recomputed per-epoch inside the loop using
    # the CURRENT stage's weights — so a stage-1 weight of 0 can still enable
    # computation in stage 2 (and vice versa). Do NOT latch them here.

    loss_log_path = os.path.join(output_dir, "loss.out")
    if start_epoch > 1:
        # Keep loss.out in 1:1 correspondence with the actual history: rows
        # past the checkpoint epoch belong to epochs the resumed run is
        # about to retrain.
        _trim_loss_log(loss_log_path, start_epoch - 1)
    write_header = (start_epoch == 1 or not os.path.exists(loss_log_path)
                    or os.path.getsize(loss_log_path) == 0)
    loss_log = open(loss_log_path, "w" if start_epoch == 1 else "a")
    if write_header:
        hdr = ("# epoch  loss  rmse_e(eV/atom)  rmse_f(eV/A)  "
               "rmse_v(eV/atom)  rmse_stress(GPa)")
        if raw_model.spin_descriptor is not None:
            hdr += "  rmse_m(eV/muB)  rmse_tau(eV)"
        if response_enabled:
            hdr += "  response_loss"
        if valid_store is not None:
            # GPUMD loss.out convention: train RMSEs, then test RMSEs.
            # (The loss column is then the VALIDATION loss — it is what
            # drives the scheduler and the best-model choice.)
            hdr += ("  rmse_e_test(eV/atom)  rmse_f_test(eV/A)  "
                    "rmse_v_test(eV/atom)  rmse_stress_test(GPa)")
            if raw_model.spin_descriptor is not None:
                hdr += "  rmse_m_test(eV/muB)  rmse_tau_test(eV)"
            if response_enabled:
                hdr += "  response_loss_test"
        loss_log.write(hdr + "\n")

    # All training hyperparameters (lr/scheduler/loss weights/stage2 ...)
    # already printed by format_config_summary above; here we just announce
    # the runtime epoch range — different from `epoch` in nep.in when
    # resuming from a checkpoint.
    stage2_tag = (f", Stage 2 from epoch {start_stage2} "
                  f"(SWA={'on' if use_swa else 'off'})") if stage2 else ""
    # In the last third of the run a candidate best is verified by a
    # frozen-weight evaluation over the full dataset before nep_best is
    # written (see the best-save block in the loop).
    true_eval_start = (2 * num_epochs) // 3 + 1
    _log("")
    if early_stop:
        monitored = "validation loss" if valid_store is not None else "train loss"
        if early_stop <= scheduler_patience:
            _log(f"WARNING: early_stop ({early_stop}) <= scheduler_patience "
                 f"({scheduler_patience}); the LR may never decay before the "
                 f"run stops. Use early_stop > scheduler_patience.")
        _log(f"Early stopping: stop if {monitored} does not improve for "
             f"{early_stop} epochs")
    _log(
        f"Training: epochs {start_epoch}..{num_epochs}"
        f"{stage2_tag}"
    )
    _log("=" * 72)

    def _save_best():
        raw_model.save_nep_txt(
            os.path.join(output_dir, "nep_best.txt"),
            max_NN_rad, max_NN_ang)

    # Early-stopping tracker on the monitored metric (sched_loss: validation
    # loss when a valid set is present, else the epoch train loss). Reset when
    # stage 2 starts, since the loss scale changes with the stage-2 weights.
    es_best = (
        float(resume_early_stop_state["best"])
        if resume_early_stop_state is not None else float("inf")
    )
    es_wait = (
        int(resume_early_stop_state["wait"])
        if resume_early_stop_state is not None else 0
    )
    prev_in_stage2 = (
        bool(resume_early_stop_state["prev_in_stage2"])
        if resume_early_stop_state is not None else False
    )

    train_t0 = time.time()

    from . import spin_ops
    fused_opt = (
        None if config["joint_rank4"]
        else spin_ops.FusedClipAMSGrad.maybe_create(
            optimizer, max_grad_norm, extra_wd_map=extra_wd_map)
    )
    # Non-finite-gradient guard flavour: with a fused CUDA optimizer the
    # skip runs GPU-side (no per-step host sync — the sync otherwise costs
    # a full launch-pipeline stall every step); anywhere else the classic
    # synchronous check runs.
    async_guard = (
        fused_opt is not None
        or (not config["joint_rank4"] and dev.type == "cuda"
            and optimizer.param_groups[0].get("fused", False)
            and getattr(optimizer, "_step_supports_amp_scaling", False))
    )

    batch_objective = _batch_objective
    if compile_on and raw_model.spin_mode:
        batch_objective = torch.compile(_batch_objective, dynamic=True)

    # The graph records one ordinary optimizer step (FP32 & FP64, with or
    # without ZBL, Stage 1 & Stage 2 when response batches are not active).
    nframes = data_store.n
    capture_updates = (
        compile_on and raw_model.spin_mode and async_guard and not use_autograd_forces
        and torch.version.hip is None and not raw_model.spin_has_typewise_cutoff
        and soc_rot_store is None
        and nframes >= 32 * min(batch_size, eval_batch_size))
    update_stream = torch.cuda.Stream(device=dev) if capture_updates else None
    acc = torch.zeros(2 if raw_model.spin_mode else 9, dtype=torch.float64, device=dev)
    static_metrics = torch.zeros_like(acc)
    max_gn_t = torch.zeros((), dtype=dtype, device=dev)
    n_bad_t = torch.zeros((), dtype=dtype, device=dev)
    cached_train_graph = None
    cached_train_key = None

    try:
        for epoch in range(start_epoch, num_epochs + 1):
            t_epoch = time.time()
            model.train()

            # Per-epoch frame-level shuffle (i.i.d. minibatches). Seeded by
            # run_seed + epoch: distinct order every epoch, reproducible for a
            # given run_seed, and resumed runs continue along the same stream
            # (run_seed is restored from the checkpoint).
            g = torch.Generator()
            g.manual_seed(run_seed + epoch)
            perm = torch.randperm(n_structs, generator=g).tolist()

            # Metric accumulators live at fixed DEVICE addresses so captured
            # CUDA graphs can be reused across epochs without recapture.
            acc.zero_()
            max_gn_t.zero_()
            n_bad_t.zero_()

            in_stage2 = stage2 and epoch >= start_stage2
            if in_stage2:
                (cur_pref_e, cur_pref_f, cur_pref_v,
                 cur_pref_m, cur_pref_tau) = (
                    stage2_pref_e, stage2_pref_f, stage2_pref_v,
                    stage2_pref_m, stage2_pref_tau)
                # Apply stage 2 lr + reset the first time we hit stage 2 in
                # THIS run — covers both the natural transition and resuming
                # from a stage-1 checkpoint whose start_epoch has already
                # crossed into stage 2 (``epoch == start_stage2`` would miss
                # the second case, leaving the optimizer on stage-1 lr).
                if not stage2_lr_applied:
                    stage2_lr_applied = True
                    # Distinguish a NATURAL stage-1 -> stage-2 crossing in this
                    # run from RESUMING a checkpoint that was already in stage 2.
                    fresh_transition = start_epoch <= start_stage2
                    _log(f"\n{'='*72}")
                    if fresh_transition:
                        # Crossing into stage 2 now: save a FULL end-of-
                        # stage-1 checkpoint (model + optimizer + scheduler
                        # state through epoch-1), so stage 2 can be redone
                        # from this exact point via resume_from after
                        # editing the stage2_* settings in nep.in. Then
                        # apply the stage-2 lr and reset the best losses
                        # (the stage-2 loss weights put them on a
                        # different scale).
                        _save_checkpoint(
                            os.path.join(output_dir, "checkpoint_stage1.pt"),
                            model, optimizer, lr_scheduler, epoch - 1,
                            best_loss, loss_weights=cur_loss_weights,
                            in_stage2=False, swa_model=None,
                            best_true_loss=best_true_loss, run_seed=run_seed,
                            best_valid_loss=best_valid_loss,
                            valid_info=cur_valid_info,
                            schedule_state=schedule_state,
                            early_stop_state={
                                "best": es_best, "wait": es_wait,
                                "prev_in_stage2": prev_in_stage2,
                            })
                        _log("Saved end-of-stage-1 checkpoint: "
                             "checkpoint_stage1.pt (redo stage 2 from it "
                             "via resume_from)")
                        for pg in optimizer.param_groups:
                            pg['lr'] = stage2_lr
                        best_loss = float("inf")
                        best_true_loss = float("inf")
                        best_valid_loss = float("inf")
                        _log(f"Stage 2 started at epoch {epoch}: "
                             f"E_w={cur_pref_e}, F_w={cur_pref_f}, "
                             f"V_w={cur_pref_v}, M_w={cur_pref_m}, "
                             f"Tau_w={cur_pref_tau}, lr={stage2_lr:.2e}")
                    else:
                        # Resumed mid-stage-2: keep the checkpoint's restored
                        # (possibly decayed) lr / optimizer / scheduler /
                        # best losses — do NOT re-apply nep.in's stage2_lr
                        # (resume = exact continuation). best losses are
                        # reset only if the loss weights changed (handled
                        # at checkpoint load).
                        cur_lr = optimizer.param_groups[0]['lr']
                        _log(f"Stage 2 resumed at epoch {epoch}: "
                             f"E_w={cur_pref_e}, F_w={cur_pref_f}, "
                             f"V_w={cur_pref_v}, M_w={cur_pref_m}, "
                             f"Tau_w={cur_pref_tau}, lr={cur_lr:.2e} "
                             f"(kept from checkpoint)")
                    _log(f"{'='*72}")
            else:
                cur_pref_e, cur_pref_f, cur_pref_v = pref_e, pref_f, pref_v
                cur_pref_m, cur_pref_tau = pref_m, pref_tau

            # Per-epoch compute eligibility: a weight of 0 means "don't compute
            # this channel". This is recomputed every epoch so a stage-1 zero
            # weight doesn't block stage-2 computation (see stage transition
            # above) — and so pref_v=0 really skips virial compute/backward.
            has_forces = data_store.has_forces and cur_pref_f > 0
            has_virial = data_store.has_virial and cur_pref_v > 0
            has_mforces = (
                raw_model.spin_descriptor is not None
                and data_store.has_mforces and cur_pref_m > 0)
            has_tau = (
                raw_model.spin_descriptor is not None
                and data_store.has_tau and cur_pref_tau > 0)

            batch_indices = [perm[start:start + batch_size]
                             for start in range(0, n_structs, batch_size)]
            # Pair response groups with the existing ordinary optimizer steps.
            # Give each complete response group equal total weight per epoch.
            if in_stage2 and response_store is not None:
                response_batches = balanced_group_step_batches(
                    response_store.response_group_ids,
                    len(batch_indices), seed=run_seed + epoch,
                )
            else:
                response_batches = []
            if soc_rot_store is not None:
                n_rot_steps = (len(batch_indices) + soc_rot_every - 1) // soc_rot_every
                rot_step_batches = _soc_rotation_step_indices(
                    soc_rot_store.n, n_rot_steps, seed=run_seed + epoch)
            else:
                rot_step_batches = []
            _tp = [0.0, 0.0]
            if _PROF and dev.type == "cuda":
                torch.cuda.reset_peak_memory_stats()
            _t_loop0 = time.perf_counter()
            do_swa = in_stage2 and swa_model is not None and epoch >= swa_start
            graph = None
            train_key = (
                cur_pref_e, cur_pref_f, cur_pref_v, cur_pref_m, cur_pref_tau,
                has_forces, has_virial, has_mforces, has_tau,
                # PyTorch Adam captures a scalar LR, FusedClipAMSGrad reads lr_t.
                optimizer.param_groups[0]["lr"] if fused_opt is None else None,
            )
            if capture_updates and not response_batches:
                if (cached_train_graph is not None
                        and cached_train_key == train_key
                        and cached_train_graph.fits(data_store, batch_indices)):
                    graph = cached_train_graph
                else:
                    from .cuda_step_graph import SpinStepGraph
                    graph = SpinStepGraph.for_epoch(
                        data_store, batch_indices, raw_model.spin_cutoff[0], headroom=0.05)
                    if graph is not None:
                        graph.configure_radial(raw_model, train_backend, has_forces or has_virial)
            # An eager epoch releases the gradients referenced by the previous graph.
            cached_train_graph = graph
            cached_train_key = train_key
            if fused_opt is not None:
                fused_opt.prepare_epoch(allocate_grads=(graph is not None))
            for store in (data_store, valid_store):
                if store is not None:
                    store.eval_graph_stream = update_stream
                    store._retain_frozen_inputs = (
                        epoch < num_epochs and update_stream is not None
                        and not getattr(store, "_gpu_resident", False)
                    )

            def step(batch):
                batch["need_mforce"] = has_mforces
                batch["need_tau"] = has_tau

                if use_autograd_forces:
                    result = compute_props(
                        batch["rij_rad"], batch["rij_ang"],
                        batch["pair_i_rad"], batch["pair_j_rad"],
                        batch["pair_i_ang"], batch["pair_j_ang"],
                        batch["atom_types"], batch["N"],
                        batch["struct_idx"], batch["num_structures"],
                        need_forces=has_forces, need_virial=has_virial,
                        backend=backend, spins=batch.get("spins"),
                        need_mforce=has_mforces,
                        need_tau=has_tau,
                        rij_spin=batch.get("rij_spin"),
                        pi_spin=batch.get("pair_i_spin"),
                        pj_spin=batch.get("pair_j_spin"),
                        include_baseline="energy_residual" not in batch)
                else:
                    result = compute_props_cached(
                        batch, need_forces=has_forces, need_virial=has_virial,
                        backend=train_backend, include_baseline=False)

                loss, metrics = batch_objective(
                    batch, result, raw_model.spin_mode, raw_model.spin_dof_type_active,
                    (cur_pref_e, cur_pref_f, cur_pref_v, cur_pref_m, cur_pref_tau),
                    has_forces, has_virial, has_mforces, has_tau)

                joint_response = []
                if response_batches:
                    for response_idx, response_weight in response_batches[
                            batch_index]:
                        response_batch = response_store.collate(response_idx)
                        curve_loss = response_from_store(
                            raw_model, response_batch, response_store,
                            train_backend).square().sum()
                        joint_response.append((response_batch, response_store,
                                               response_loss_weight * response_weight))
                        loss = loss + (
                            response_loss_weight * response_weight
                            * curve_loss
                        )

                if soc_rot_store is not None and (batch_index % soc_rot_every == 0):
                    rot_step = batch_index // soc_rot_every
                    rot_indices = rot_step_batches[rot_step]
                    rot_gen = torch.Generator()
                    rot_gen.manual_seed(run_seed + epoch * 1_000_003 + batch_index * 1009)
                    rot_loss = _soc_rotation_hinge_loss(
                        raw_model, soc_rot_store, rot_indices,
                        deadzone_ev=soc_deadzone_ev, generator=rot_gen,
                        backend=train_backend,
                    )
                    loss = loss + soc_rot_weight * rot_loss

                if fused_opt is not None:
                    if graph is not None:
                        fused_opt.zero_grads()
                    else:
                        optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    static_metrics.copy_(metrics)
                    fused_opt.step(n_bad_t, max_gn_t, use_flat_grad=False,
                                   acc_t=acc, metrics_t=static_metrics)
                    if do_swa and graph is None:
                        swa_model.update_parameters(raw_model)
                    return

                optimizer.zero_grad(set_to_none=True)
                loss.backward()

                if max_grad_norm > 0:
                    gn_t = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), max_grad_norm)
                else:
                    gn_t = torch.sqrt(sum(
                        p.grad.norm()**2 for p in raw_model.parameters()
                        if p.grad is not None))

                if async_guard:
                    bad = (~torch.isfinite(gn_t)).to(dtype)
                    ok_f = (1.0 - bad).to(torch.float64)
                    _apply_extra_decoupled_wd(
                        extra_wd_entries, optimizer.param_groups[0]["lr"],
                        weight_decay, ok_factor=ok_f)
                    optimizer.found_inf = bad
                    optimizer.step()
                    n_bad_t.add_(bad)
                else:
                    gn = float(gn_t)
                    if not np.isfinite(gn):
                        optimizer.zero_grad(set_to_none=True)
                        return
                    _apply_extra_decoupled_wd(
                        extra_wd_entries, optimizer.param_groups[0]["lr"], weight_decay)
                    optimizer_step(
                        optimizer, raw_model, batch,
                        (cur_pref_e, cur_pref_f, cur_pref_v, cur_pref_m, cur_pref_tau),
                        train_backend, schedule_state,
                        **({"responses": joint_response} if joint_response else {}))
                    ok_f = 1.0

                if do_swa and graph is None:
                    swa_model.update_parameters(raw_model)

                acc.add_(ok_f * metrics)
                torch.maximum(max_gn_t, torch.nan_to_num(gn_t, 0.0, 0.0, 0.0), out=max_gn_t)

            stream_scope = graph.stream_scope(update_stream) if graph else contextlib.nullcontext()
            capture_flags = []
            if graph is not None and fused_opt is None:
                capture_flags = [group["capturable"] for group in optimizer.param_groups]
                for group in optimizer.param_groups:
                    group["capturable"] = True
            try:
                with stream_scope:
                    if graph is not None and getattr(data_store, "_gpu_resident", False):
                        for batch_index, idx in enumerate(batch_indices):
                            graph.run_gpu(idx, step)
                            if do_swa:
                                swa_model.update_parameters(raw_model)
                    else:
                        batches = (iter_collated(data_store, batch_indices) if graph is None
                                   else iter_collated(data_store, batch_indices, layout=graph))
                        for batch_index, batch in enumerate(_timed_iter(
                                batches, _tp, _PROF >= 2 and dev.type == "cuda")):
                            if graph is None:
                                step(batch)
                            else:
                                graph.run(batch, step)
                                if do_swa:
                                    swa_model.update_parameters(raw_model)
            finally:
                for group, flag in zip(optimizer.param_groups, capture_flags):
                    group["capturable"] = flag
            if fused_opt is not None:
                fused_opt.sync_step_to_state()
            if graph is not None and _PROF:
                _log(f"  [prof] replayed {graph.replayed}/{graph.steps} CUDA training steps")

            if _PROF:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                _t_train_wall = time.perf_counter() - _t_loop0

            # One epoch-level fetch of every device accumulator (the only
            # metric sync of the epoch).
            stats = acc.tolist()
            sum_e_resid, sum_e_weight = stats[-2:]
            max_gn = float(max_gn_t)
            n_bad = int(n_bad_t)
            if n_bad:
                _log(f"  warning: {n_bad} step(s) skipped this epoch "
                     f"(non-finite gradient norm)")


            # Analytical b1 (GPUMD-style), folded into the training pass: b1
            # absorbs this epoch's mean per-atom energy residual. Updated AFTER
            # the batch loop but BEFORE the best-model eval / nep_best save, so
            # the saved weights and offset stay consistent. ``b1`` is not a
            # gradient parameter (see the optimizer exclusion above).
            if sum_e_weight > 0:
                with torch.no_grad():
                    raw_model.b1.add_(sum_e_resid / sum_e_weight)

            # Per-sample (not per-batch) averaging so avg_loss is self-
            # consistent with rmse_{e,f,v}: avg_loss == \Sigma pref_X * MSE_X
            # where each MSE_X aggregates over all samples in the epoch.
            from .constants import EV_PER_A3_TO_GPa
            # Spin losses contain derivatives with respect to the magnetic
            # coordinates. Evaluate the frozen end-of-epoch weights on the
            # complete training set so logging, scheduling and nep_best all
            # use the same model state rather than moving minibatch averages.
            if raw_model.spin_descriptor is not None:
                (avg_loss, rmse_e, rmse_f, rmse_v, rmse_s,
                 rmse_m, rmse_t) = _evaluate_true_loss(
                    data_store, eval_batch_size, raw_model,
                    compute_props, compute_props_cached,
                    use_autograd_forces, train_backend,
                    cur_pref_e, cur_pref_f, cur_pref_v,
                    cur_pref_m, cur_pref_tau, dtype, dev)
                rmse_s_gpa = rmse_s * EV_PER_A3_TO_GPa
            else:
                (sum_le, sum_lf, sum_lv, sum_ls, sum_e_structs,
                 sum_f_atoms, sum_v_structs, _, _) = stats
                mse_e = sum_le / max(sum_e_structs, 1)
                mse_f = sum_lf / max(sum_f_atoms, 1) if sum_lf > 0 else 0.0
                mse_v = sum_lv / max(sum_v_structs, 1) if sum_lv > 0 else 0.0
                mse_s = sum_ls / max(sum_v_structs, 1) if sum_ls > 0 else 0.0
                avg_loss = (cur_pref_e * mse_e + cur_pref_f * mse_f
                            + cur_pref_v * mse_v)
                # Output units: eV/atom (E, V), eV/A (F), GPa (stress).
                rmse_e = np.sqrt(mse_e)
                rmse_f = np.sqrt(mse_f)
                rmse_v = np.sqrt(mse_v)
                rmse_s_gpa = np.sqrt(mse_s) * EV_PER_A3_TO_GPa
                rmse_m = rmse_t = 0.0

            response_metric = None
            if in_stage2 and response_store is not None:
                response_metric = evaluate_response_loss(
                    response_store, eval_batch_size, raw_model,
                    train_backend)
                avg_loss += response_loss_weight * response_metric

            # Validation: frozen-weight full pass every epoch (b1 already
            # train-fitted by the analytical update above; never re-fitted on
            # validation data). This loss drives the plateau scheduler and
            # the best-model choice below — the anti-overfitting signal.
            _t_v0 = time.perf_counter()
            valid_loss = None
            valid_response_metric = None
            if valid_store is not None:
                (valid_loss, v_rmse_e, v_rmse_f, v_rmse_v, v_rmse_s,
                 v_rmse_m, v_rmse_t) = \
                    _evaluate_valid_loss(
                        valid_store, eval_batch_size, raw_model,
                        compute_props, compute_props_cached,
                        use_autograd_forces, train_backend,
                        cur_pref_e, cur_pref_f, cur_pref_v,
                        cur_pref_m, cur_pref_tau, dtype, dev)
                if in_stage2 and valid_response_store is not None:
                    valid_response_metric = evaluate_response_loss(
                        valid_response_store, eval_batch_size, raw_model,
                        train_backend)
                    valid_loss += (
                        response_loss_weight * valid_response_metric)
            if _PROF and dev.type == "cuda":
                torch.cuda.synchronize()
            _t_valid = time.perf_counter() - _t_v0
            dt = time.time() - t_epoch

            # With a validation set, the validation loss IS the run's loss:
            # it drives the plateau scheduler, the best-model choice, and the
            # displayed/logged "loss" value (the train RMSE columns remain).
            sched_loss = valid_loss if valid_loss is not None else avg_loss
            if in_stage2 and stage2_scheduler is not None:
                _scheduler_step(stage2_scheduler, sched_loss,
                                lr_scheduler_mode, optimizer, stop_lr)
            elif not in_stage2:
                _scheduler_step(lr_scheduler, sched_loss,
                                lr_scheduler_mode, optimizer, stop_lr)

            # Early stopping on the monitored metric. Improvement uses the same
            # 1e-4 relative threshold as ReduceLROnPlateau, so "no improvement"
            # means the same thing to both. The counter resets when stage 2
            # begins (the loss scale shifts with the stage-2 weights). In DDP
            # every rank sees the identical (all-reduced) sched_loss, so all
            # ranks reach the same decision and stop together.
            #
            # Early stop is per-STAGE (MACE-style): if stage 1 plateaus while
            # a stage 2 is configured but not yet started, the run jumps into
            # stage 2 at the next epoch instead of terminating — only a
            # plateau in the final stage ends the run. The advanced
            # start_stage2 is saved in the checkpoint so a resumed run stays
            # in stage 2 (nep.in's start_stage2 would say otherwise).
            stop_now = False
            if early_stop:
                if in_stage2 and not prev_in_stage2:
                    es_best = float("inf")
                    es_wait = 0
                if sched_loss < es_best * (1.0 - 1e-4):
                    es_best = sched_loss
                    es_wait = 0
                else:
                    es_wait += 1
                    if es_wait >= early_stop:
                        if stage2 and not in_stage2:
                            _log(f"Early stop (stage 1): {monitored} did "
                                 f"not improve for {early_stop} epochs — "
                                 f"starting stage 2 at epoch {epoch + 1} "
                                 f"(was scheduled for epoch {start_stage2}).")
                            start_stage2 = epoch + 1
                            es_best = float("inf")
                            es_wait = 0
                        else:
                            stop_now = True
            prev_in_stage2 = in_stage2

            row = (f"{epoch} {sched_loss:.6e} {rmse_e:.6f} "
                   f"{rmse_f:.6f} {rmse_v:.6f} {rmse_s_gpa:.4f}")
            if raw_model.spin_descriptor is not None:
                row += f" {rmse_m:.6f} {rmse_t:.6f}"
            if response_enabled:
                row += (f" {response_metric:.6e}"
                        if response_metric is not None else " nan")
            if valid_loss is not None:
                row += (f" {v_rmse_e:.6f} {v_rmse_f:.6f} {v_rmse_v:.6f} "
                        f"{v_rmse_s:.4f}")
                if raw_model.spin_descriptor is not None:
                    row += f" {v_rmse_m:.6f} {v_rmse_t:.6f}"
                if response_enabled:
                    row += (f" {valid_response_metric:.6e}"
                            if valid_response_metric is not None else " nan")
            loss_log.write(row + "\n")
            loss_log.flush()

            stage_str = "[S2] " if in_stage2 else ""
            cur_lr = optimizer.param_groups[0]['lr']
            v_str = (f" | V {rmse_v:.5f} eV/atom | S {rmse_s_gpa:.3f} GPa"
                     if has_virial else "")
            spin_str = ""
            if has_mforces:
                spin_str += f" | M {rmse_m:.5f} eV/muB"
            if has_tau:
                spin_str += f" | T {rmse_t:.5f} eV"
            if response_metric is not None:
                spin_str += f" | Gcurve {response_metric:.4f}"
            valid_str = ""
            if valid_loss is not None:
                valid_str = (f" | test E {v_rmse_e:.5f} F {v_rmse_f:.5f}"
                             + (f" V {v_rmse_v:.5f} S {v_rmse_s:.3f}"
                                if has_virial else ""))
                if raw_model.spin_descriptor is not None:
                    if valid_store.has_mforces and cur_pref_m > 0:
                        valid_str += f" M {v_rmse_m:.5f}"
                    if valid_store.has_tau and cur_pref_tau > 0:
                        valid_str += f" T {v_rmse_t:.5f}"
                if valid_response_metric is not None:
                    valid_str += f" Gcurve {valid_response_metric:.4f}"
            line = (f"{stage_str}Epoch {epoch:4d} | loss {sched_loss:.4e} | "
                    f"E {rmse_e:.5f} eV/atom | F {rmse_f:.5f} eV/A"
                    f"{v_str}{spin_str}{valid_str} | gnorm {max_gn:.1f} | "
                    f"lr {cur_lr:.2e} | {dt:.1f}s")
            if epoch % print_interval == 0 or epoch == 1:
                _log(line)
            else:
                _out_log_file.write(line + "\n")
                _out_log_file.flush()

            # Best-model bookkeeping.
            # With a validation set, nep_best is simply the epoch with the
            # lowest validation loss — valid_loss is already a frozen-weight
            # true evaluation (computed every epoch), so the noisy-proxy /
            # true-eval two-step below is unnecessary. best_loss still tracks
            # the train loss for the log / checkpoint.
            #
            # Without validation: avg_loss averages over weights that keep
            # moving within the epoch, so it is a noisy proxy for the
            # end-of-epoch weights actually saved. Early in the run that is
            # fine (the model improves much faster than the noise). In the
            # last third — where best really gets decided — a new avg_loss
            # minimum only NOMINATES the weights: they become nep_best only
            # if a frozen-weight pass over the full dataset (same masks and
            # averaging as the screen numbers) beats the best true loss so
            # far. The final epoch is always evaluated, so nep_best can
            # never end up worse than nep_final.
            new_min = avg_loss < best_loss
            if new_min:
                best_loss = avg_loss
            if valid_store is not None:
                if valid_loss < best_valid_loss:
                    best_valid_loss = valid_loss
                    _save_best()
            elif (epoch < true_eval_start
                  or raw_model.spin_descriptor is not None):
                if new_min:
                    if raw_model.spin_descriptor is not None:
                        best_true_loss = avg_loss
                    _save_best()
            elif new_min or epoch == num_epochs or stop_now:
                t_loss, _te, _tf, _tv, _ts, _tm, _tt = _evaluate_true_loss(
                    data_store, eval_batch_size, raw_model,
                    compute_props, compute_props_cached,
                    use_autograd_forces, train_backend,
                    cur_pref_e, cur_pref_f, cur_pref_v,
                    cur_pref_m, cur_pref_tau, dtype, dev)
                if t_loss < best_true_loss:
                    best_true_loss = t_loss
                    _save_best()

            if epoch % checkpoint_interval == 0 or epoch == num_epochs or stop_now:
                _save_checkpoint(
                    ckpt_path, model, optimizer,
                    stage2_scheduler if in_stage2 else lr_scheduler,
                    epoch, best_loss, loss_weights=cur_loss_weights,
                    in_stage2=in_stage2,
                    swa_model=swa_model if in_stage2 else None,
                    best_true_loss=best_true_loss, run_seed=run_seed,
                    best_valid_loss=best_valid_loss,
                    valid_info=cur_valid_info,
                    schedule_state=schedule_state,
                    early_stop_state={
                        "best": es_best, "wait": es_wait,
                        "prev_in_stage2": prev_in_stage2,
                    },
                    start_stage2=start_stage2)

            # Interim predict — overwrites the same output files, so users can
            # refresh the parity plot live. Runs on the CURRENT-epoch weights
            # (not nep_best) so the predict loss matches what was just logged
            # for this epoch: it should fall between this epoch's and the next
            # epoch's displayed loss (current weights = end-of-epoch, whereas
            # the screen average covers weights that were still improving
            # throughout the epoch).
            # Skip on the final epoch — the end-of-training predict (below)
            # immediately overwrites these files with the final-epoch result.
            if (prediction_interval > 0
                    and epoch % prediction_interval == 0
                    and epoch != num_epochs):
                # Silent interim predict — reuses data_store's preprocessed
                # neighbor lists + basis (no xyz re-read, no recompute).
                predict_from_store(raw_model, data_store, output_dir,
                                   batch_size=eval_batch_size, backend=backend,
                                   verbose=False)
                if valid_store is not None:
                    predict_from_store(raw_model, valid_store, output_dir,
                                       batch_size=eval_batch_size,
                                       backend=backend, verbose=False,
                                       suffix="test")

            if _PROF:
                if dev.type == "cuda":
                    torch.cuda.synchronize()
                    _pa = torch.cuda.max_memory_allocated() / 2**30
                    _pr = torch.cuda.max_memory_reserved() / 2**30
                else:
                    _pa = _pr = 0.0
                _t_tail = (time.perf_counter() - _t_v0) - _t_valid
                _log(f"  [prof] train {_t_train_wall:6.2f}s "
                     f"(data-wait {_tp[0]:6.2f} step-cpu {_tp[1]:6.2f}) | "
                     f"valid {_t_valid:5.2f}s tail {_t_tail:5.2f}s | "
                     f"peak alloc {_pa:.2f} res {_pr:.2f} GiB")

            if stop_now:
                _log(f"Early stop: {monitored} did not improve for "
                     f"{early_stop} epochs (stopped at epoch {epoch}/"
                     f"{num_epochs}).")
                break
    finally:
        # Final prediction can use the memory occupied by the epoch-only input cache.
        for store in (data_store, valid_store):
            if store is not None:
                store._frozen_inputs = None
                store.eval_graph_stream = None
        if loss_log is not None:
            loss_log.close()

    # Final-epoch model (what the current weights actually are). b1 is already
    # exact for these weights: the final epoch (epoch == num_epochs) always
    # runs the best-model eval, which solves and sets the optimal b1. Do NOT
    # recompute it here — that would give nep_final a different (lower-loss) b1
    # than the value the best-model comparison used, which could make nep_final
    # beat the saved nep_best.
    raw_model.save_nep_txt(os.path.join(output_dir, "nep_final.txt"),
                           max_NN_rad, max_NN_ang)
    # SWA-averaged model (only when user opted in and stage 2 ran).
    if swa_model is not None and int(swa_model.n_averaged.item()) == 0:
        _log("SWA window never reached (run ended before swa_start) — "
             "nep_average.txt not written")
        swa_model = None
    if swa_model is not None:
        swa_state = swa_model.module.state_dict()
        # Keep a copy of the final-epoch weights so we can restore them
        # after saving SWA — the end-of-training predict below must see
        # final weights, not SWA-averaged ones.
        final_state = {k: v.clone() for k, v in raw_model.state_dict().items()}
        raw_model.load_state_dict(swa_state)
        recompute_b1_shift(
            raw_model, data_store, eval_batch_size, backend
        )
        raw_model.save_nep_txt(os.path.join(output_dir, "nep_average.txt"),
                               max_NN_rad, max_NN_ang)
        raw_model.load_state_dict(final_state)
        _log("SWA model saved to nep_average.txt (b1 re-solved for the "
             "averaged weights)")

    train_time = time.time() - train_t0
    h, rem = divmod(train_time, 3600)
    m_, s = divmod(rem, 60)
    if valid_store is not None:
        _log(f"\nDone. Best validation loss (nep_best): "
             f"{best_valid_loss:.6e}")
    else:
        _log(f"\nDone. Best loss: {best_loss:.6e}")
    _log(f"Training time: {int(h):02d}:{int(m_):02d}:{s:04.1f}")

    # End-of-training predict reuses the in-memory data_store (no xyz re-read)
    # and the final-epoch weights in raw_model (no model-file round-trip).
    _log("\nRunning prediction on training set (final-epoch model)...")
    pred_t0 = time.time()
    predict_from_store(raw_model, data_store, output_dir,
                       batch_size=eval_batch_size, backend=backend,
                       verbose=False)
    if valid_store is not None:
        predict_from_store(raw_model, valid_store, output_dir,
                           batch_size=eval_batch_size, backend=backend,
                           verbose=False, suffix="test")
    _log(f"  Prediction time: {time.time() - pred_t0:.1f}s")

    total_time = time.time() - total_t0
    h, rem = divmod(total_time, 3600)
    m_, s = divmod(rem, 60)
    _log(f"\nTotal time (data + train + predict): "
         f"{int(h):02d}:{int(m_):02d}:{s:04.1f}")
    _log(f"Output: {output_dir}/")
    _out_log_file.close()
