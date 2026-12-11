"""Replay analytical spin batches with fixed CUDA addresses and isolated padding."""

from contextlib import contextmanager
from math import prod

import numpy as np
import torch


class SpinStepGraph:
    @classmethod
    def for_epoch(cls, store, indices, cutoff):
        if len(indices) < 32 or store.contrast_specs is not None:
            return None
        coverage = (store.n_energy, store.n_forces, store.n_virial,
                    store.n_mforces, store.n_tau)
        if any(count not in (0, store.n) for count in coverage):
            return None

        # A zero-edge batch can disconnect parameters from the loss. Turning
        # a missing gradient into a zero gradient would change the Adam step.
        # Avoid padding highly disparate cell sizes up to the largest batch.
        counts = (store._nat, store._nrad, store._nang, store._nspin)
        starts = np.cumsum([0] + [len(batch) for batch in indices[:-1]])
        order = np.concatenate(indices)
        totals = [np.add.reduceat(axis[order], starts) for axis in counts]
        if any(axis.min() == 0 or axis.max() > 1.5 * axis.mean() for axis in totals):
            return None
        return cls(store, totals, max(map(len, indices)), cutoff)

    def __init__(self, store, totals, max_batch, spin_cutoff):
        self.store = store
        self.shared_edges = getattr(store, "_same_spin_edges", False) and spin_cutoff == store._rc_r
        self.layout = {}
        self.sizes = {}
        self.flags = {}
        self.buffers = {}
        self.static = None
        self.graph = None
        self.steps = 0
        self.replayed = 0

        def capacity(counts, quantum, extra=0):
            peak = int(counts.max()) + extra
            return ((peak + quantum - 1) // quantum) * quantum

        self.atoms = capacity(totals[0], 16, extra=1)
        self.structures = max_batch + 1
        self.edges = {kind: capacity(counts, 256) for kind, counts in
                      zip(("rad", "ang", "spin"), totals[1:])}
        self.radii = dict(rad=store._rc_r, ang=store._rc_a, spin=spin_cutoff)

    @contextmanager
    def stream_scope(self, stream):
        caller = torch.cuda.current_stream(self.store.device)
        stream.wait_stream(caller)
        try:
            with torch.cuda.stream(stream):
                yield
        finally:
            caller.wait_stream(stream)

    def _rows(self, key):
        if key.startswith(("rij_", "pair_i_", "pair_j_")):
            return self.edges[key.rsplit("_", 1)[-1]]
        if key in ("atom_types", "struct_idx", "forces", "force_mask", "spins",
                   "spin_tangent", "mforces", "mforce_mask", "tau", "tau_mask"):
            return self.atoms
        return self.structures

    def _init_layout(self, batch):
        self.flags = {key: batch[key] for key in ("has_e", "has_f", "has_v", "has_m", "has_tau")}
        keys = self.store._DEVICE_KEYS + self.store._SPIN_DEVICE_KEYS + ("energy_residual",)
        for key in keys:
            if self.shared_edges and key in ("pair_i_spin", "pair_j_spin", "rij_spin"):
                continue
            if key not in batch:
                continue
            tensor = batch[key]
            dtype = tensor.dtype
            shape = (self._rows(key), *tensor.shape[1:])
            size = prod(shape)
            alignment = 128 // tensor.element_size()
            offset = ((self.sizes.get(dtype, 0) + alignment - 1) // alignment) * alignment
            self.layout[key] = dtype, offset, size, shape
            self.sizes[dtype] = offset + size

    def stage(self, batch):
        """Pack one real batch on the prefetch thread into pinned buffers."""
        if not self.layout:
            self._init_layout(batch)
        hosts = {dtype: torch.empty(size, dtype=dtype, pin_memory=True)
                 for dtype, size in self.sizes.items()}
        dummy_atoms = torch.arange(batch["N"], self.atoms, dtype=torch.long)
        for key, (dtype, offset, size, shape) in self.layout.items():
            tensor = batch[key]
            dest = hosts[dtype].narrow(0, offset, size).view(shape)
            dest[:len(tensor)].copy_(tensor)
            tail = dest[len(tensor):]
            if not tail.numel():
                continue
            # Extra atoms and edges belong only to the masked dummy structure.
            if key.startswith("pair_"):
                # Each extra edge is a self-edge of a masked dummy atom. Spread
                # them so the center reductions do not contend for a single row.
                complete = (len(tail) // len(dummy_atoms)) * len(dummy_atoms)
                tail[:complete].view(-1, len(dummy_atoms)).copy_(dummy_atoms)
                tail[complete:].copy_(dummy_atoms[:len(tail) - complete])
            elif key.startswith("rij_"):
                tail.zero_()
                tail[:, 0].fill_(self.radii[key.rsplit("_", 1)[-1]])
            elif key == "struct_idx":
                tail.fill_(self.structures - 1)
            else:
                tail.fill_(1 if key in ("natoms", "volumes") else 0)
        return hosts

    def frozen_batches(self, batches, count, batch_size, retain):
        """Reuse only immutable inputs of the fixed-order training/validation pass."""
        cache = self.store._frozen_inputs
        if cache is not None:
            width, layout, sizes, flags, slabs = cache
            if width == batch_size:
                self.layout, self.sizes, self.flags = layout, sizes, flags
                for index in range(count):
                    yield {dtype: slab[index] for dtype, slab in slabs.items()}
                return
            self.store._frozen_inputs = None
            del slabs, cache

        slabs = None
        for index, hosts in enumerate(batches):
            if retain and index == 0:
                needed = count * sum(buf.numel() * buf.element_size() for buf in hosts.values())
                free, _ = torch.cuda.mem_get_info(self.store.device)
                if needed <= free // 4:
                    try:
                        slabs = {dtype: torch.empty((count, buf.numel()), dtype=dtype,
                                                    device=self.store.device)
                                 for dtype, buf in hosts.items()}
                    except torch.cuda.OutOfMemoryError:
                        # The allocator can reject a contiguous slab even with free memory.
                        slabs = None
            if slabs is None:
                yield hosts
            else:
                target = {dtype: slab[index] for dtype, slab in slabs.items()}
                for dtype, buf in hosts.items():
                    target[dtype].copy_(buf, non_blocking=True)
                yield target
        if slabs is not None:
            self.store._frozen_inputs = (batch_size, self.layout, self.sizes, self.flags, slabs)

    def run(self, hosts, step):
        if self.static is None:
            self.buffers = {dtype: torch.empty(size, dtype=dtype, device=self.store.device)
                            for dtype, size in self.sizes.items()}
            self.static = {key: self.buffers[dtype].narrow(0, offset, size).view(shape)
                           for key, (dtype, offset, size, shape) in self.layout.items()}
            if self.shared_edges:
                for prefix in ("pair_i_", "pair_j_", "rij_"):
                    self.static[prefix + "spin"] = self.static[prefix + "rad"]
            self.static.update(self.flags, N=self.atoms, num_structures=self.structures)
        for dtype, buffer in hosts.items():
            self.buffers[dtype].copy_(buffer, non_blocking=True)
        self.steps += 1
        if self.graph is None:
            def execute():
                batch = self.static.copy()
                (batch["fk_rad"], batch["fkp_rad"], batch["d12inv_rad"], batch["fk_ang"],
                 batch["fkp_ang"], batch["d12inv_ang"], batch["blm"]) = self.store._basis_fn(
                    batch["rij_rad"], batch["rij_ang"])
                step(batch)

            if self.steps <= 2:
                execute()
                return
            self.graph = torch.cuda.CUDAGraph()
            # CPU prefetch may pin unrelated host buffers while this thread records.
            with torch.cuda.graph(self.graph, stream=torch.cuda.current_stream(),
                                  capture_error_mode="thread_local"):
                execute()
        self.graph.replay()
        self.replayed += 1
