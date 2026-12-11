"""Replay analytical spin batches with fixed CUDA addresses and isolated padding."""

from contextlib import contextmanager
from copy import copy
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
        if self.shared_edges and not hasattr(store, "_spin_unclamped_radial"):
            # StreamDataStore also accepts externally prepared edges. Use the
            # ordinary radial basis only when no spin distance needs clamping.
            store._spin_unclamped_radial = all(
                bool((chunk.abs().amax(dim=1) > 1.e-12).all())
                for chunk in store._rij_r_all.split(262144)
            )
        self.share_radial = self.shared_edges and store._spin_unclamped_radial and spin_cutoff > 1.e-12
        self.layout = {}
        self.sizes = {}
        self.flags = {}
        self.buffers = {}
        self.static = None
        self.graph = None
        self.direct_radial = False
        self.direct_angular = False
        self.fused_spin_inputs = False
        self._copy_stream = None
        self._allow_overlap = True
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

    def configure_radial(self, model, backend, derivative):
        from . import pair_contraction
        self.direct_radial = (
            self.share_radial and derivative and backend == "mulsum"
            and max(self.edges["rad"], self.edges["ang"]) <= (2**31 - 1) // 9
            and pair_contraction.supports_shared_radial(model))
        self.direct_angular = (self.direct_radial and model.l_max_3b == model.n_max_angular == 4
                               and self.edges["ang"] <= (2**31 - 1) // 24
                               and self.atoms <= (2**31 - 1) // 120)

        descriptor = model.spin_descriptor
        self.fused_spin_inputs = (self.direct_angular and descriptor.spin_l_max == descriptor.spin_order == 2
                                  and descriptor.basis_size_radial == model.basis_size_radial)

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
                repeats, extra = divmod(len(tail), len(dummy_atoms))
                split = extra * (repeats + 1)
                if extra:
                    tail[:split].view(extra, repeats + 1).copy_(dummy_atoms[:extra, None])
                if repeats:
                    tail[split:].view(-1, repeats).copy_(dummy_atoms[extra:, None])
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

    def evaluate_cached_pair(self, count, batch_size, evaluate, totals):
        """Overlap two independent read-only model evaluations on cached device slabs."""
        cache = self.store._frozen_inputs
        if (not self.direct_angular or cache is None or cache[0] != batch_size
                or getattr(self.store, "_serial_eval_width", None) == batch_size):
            return False
        try:
            self._evaluate_cached_pair(count, batch_size, evaluate, totals)
        except torch.cuda.OutOfMemoryError:
            # The caller can replay all batches using its untouched graph and totals.
            self.store._serial_eval_width = batch_size
            return False
        return True

    def _evaluate_cached_pair(self, count, batch_size, evaluate, totals):
        self.layout, self.sizes, self.flags = self.store._frozen_inputs[1:4]
        primary = torch.cuda.current_stream(self.store.device)
        secondary = torch.cuda.Stream(device=self.store.device)
        workers = (copy(self), copy(self))
        partial = totals.new_zeros((2, totals.numel()))

        def first(batch):
            evaluate(batch, partial[0])

        def second(batch):
            evaluate(batch, partial[1])

        secondary.wait_stream(primary)
        try:
            batches = self.frozen_batches((), count, batch_size, False)
            for index, hosts in enumerate(batches):
                if index % 2:
                    with torch.cuda.stream(secondary):
                        workers[1].run(hosts, second)
                else:
                    workers[0].run(hosts, first)
        finally:
            primary.wait_stream(secondary)
        totals.add_(partial[0] + partial[1])

    def _copy_inputs(self, hosts):
        # A frozen evaluation batch is already on the device. During warmup
        # and graph capture the ordinary copy also establishes the static inputs.
        overlap = (self.graph is not None and self._allow_overlap
                   and all(buf.device.type == "cpu" and buf.is_pinned() for buf in hosts.values()))
        if overlap and self._copy_stream is None:
            try:
                self._incoming = {key: torch.empty_like(buf) for key, buf in self.buffers.items()}
            except torch.cuda.OutOfMemoryError:
                self._allow_overlap = overlap = False
            else:
                self._copy_stream = torch.cuda.Stream(device=self.store.device)
                self._copy_stream.wait_stream(torch.cuda.current_stream(self.store.device))
                self._incoming_ready = torch.cuda.Event()
                self._incoming_read = torch.cuda.Event()
                for buf in self._incoming.values():
                    buf.record_stream(self._copy_stream)

        if overlap:
            compute = torch.cuda.current_stream(self.store.device)
            with torch.cuda.stream(self._copy_stream):
                # Before its first record an event wait is a no-op. On reuse,
                # the previous device-to-device copy must finish before the host writes.
                self._copy_stream.wait_event(self._incoming_read)
                for key, buf in hosts.items():
                    self._incoming[key].copy_(buf, non_blocking=True)
                self._incoming_ready.record()
            compute.wait_event(self._incoming_ready)
            hosts = self._incoming

        for key, buf in hosts.items():
            self.buffers[key].copy_(buf, non_blocking=True)
        if overlap:
            self._incoming_read.record(compute)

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
        self._copy_inputs(hosts)
        self.steps += 1
        if self.graph is None:
            def execute():
                batch = self.static.copy()
                batch["_fixed_spin_graph"] = True
                batch["_ordered_centers"] = self.store.ordered_centers
                batch["_direct_radial"] = self.direct_radial
                batch["_direct_angular"] = self.direct_angular
                batch["_shared_radial_basis"] = self.share_radial
                if self.fused_spin_inputs:
                    batch["_fused_spin_inputs"] = True
                else:
                    (batch["fk_rad"], batch["fkp_rad"], batch["d12inv_rad"], batch["fk_ang"],
                     batch["fkp_ang"], batch["d12inv_ang"], batch["blm"]) = self.store._basis_fn(
                        batch["rij_rad"], batch["rij_ang"], self.direct_radial, self.direct_angular)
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
