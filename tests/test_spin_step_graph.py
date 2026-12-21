from types import SimpleNamespace

import numpy as np
import pytest
import torch

from torchnep.cuda_step_graph import SpinStepGraph


def _spin_frame():
    config = dict(spin_mode=True, type_names=["Fe"], cutoff_radial=4., cutoff_angular=3.,
                  basis_size_radial=2, basis_size_angular=2, l_max=[2])
    frame = dict(natoms=2, atom_types=np.zeros(2, dtype=np.int64), spins=np.ones((2, 3)))
    for kind in ("rad", "ang", "spin"):
        frame["pair_i_" + kind] = np.array([0, 1])
        frame["pair_j_" + kind] = np.array([1, 0])
        frame["rij_" + kind] = np.array([[1., 0., 0.], [-1., 0., 0.]])
    return config, frame


def test_staged_ddp_label_missing_from_first_batch(monkeypatch):
    from torchnep.train import StreamDataStore, _batch_objective

    config, frame = _spin_frame()
    frames = [frame] + [dict(frame, mforces=np.ones((2, 3)))] * 31
    store = StreamDataStore(frames, torch.device("cpu"), torch.float32, config)
    store.set_energy_reference(torch.zeros(1))
    graph = SpinStepGraph.for_epoch(store, [[i] for i in range(32)], 4., allow_partial=True)
    allocate = torch.empty
    def unpinned(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", unpinned)
    for i in (0, 1):
        hosts = store._assemble_cpu([i], graph)
        graph._ensure_static_from_layout()
        graph._copy_inputs(hosts)
        x = torch.tensor(0., requires_grad=True)
        result = dict(Etot=x.expand(graph.structures), mforces=x.expand(graph.atoms, 3))
        loss, _ = _batch_objective(graph.static, result, 1, torch.tensor([True]), (1.,)*5,
                                   False, False, True, False, torch.tensor([1, 1, 1, 2, 1]), 2)
        assert (loss.item(), torch.autograd.grad(loss, x)[0].item()) == (
            (2., -4.) if i else (0., 0.))


def test_gpu_resident_oom_keeps_cpu_collate(monkeypatch):
    from torchnep import spin_ops
    from torchnep.train import StreamDataStore

    config, frame = _spin_frame()
    store = StreamDataStore([frame], torch.device("cpu"), torch.float32, config)
    def oom(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError()
    with monkeypatch.context() as m:
        m.setenv("TORCHNEP_GPU_RESIDENT", "1")
        m.setattr(store, "device", torch.device("cuda"))
        m.setattr(spin_ops, "_extension", lambda: object())
        m.setattr(torch.cuda, "mem_get_info", lambda dev: (2**30, 2**30))
        m.setattr(torch.Tensor, "to", oom)
        store._init_gpu_resident()
    assert not store._gpu_resident
    store.set_energy_reference(torch.zeros(1))
    assert store.collate([0])["N"] == 2


@pytest.mark.parametrize("ineligible", [None, "short", "missing", "empty", "outlier", "contrast"])
def test_graph_requires_uniform_labels_and_nonempty_similar_batches(ineligible):
    counts = np.full(65, 4)
    store = SimpleNamespace(n=65, n_energy=65, n_forces=0, n_virial=65, n_mforces=65, n_tau=0,
                            _nat=counts, _nrad=counts, _nang=counts, _nspin=counts.copy(),
                            _rc_r=4.0, _rc_a=3.0, contrast_specs=None)
    batches = [list(range(i, min(i + 2, 65))) for i in range(0, 65, 2)]
    if ineligible == "short":
        batches = batches[:10]
    if ineligible == "missing":
        store.n_virial -= 1
    if ineligible == "empty":
        store._nspin[-1] = 0
    if ineligible == "outlier":
        store._nspin[-1] = 30
    if ineligible == "contrast":
        store.contrast_specs = [None] * 65
    graph = SpinStepGraph.for_epoch(store, batches, 4.0)
    assert (graph is None) == (ineligible is not None)
    if graph is not None:
        assert graph.atoms > 8
        assert graph.structures == 3
        assert graph.edges["spin"] >= 8

@pytest.mark.parametrize("mode", ["reuse", "budget", "allocation", "single_pass"])
def test_frozen_inputs_reuse_or_stream_all_batches(monkeypatch, mode):
    graph = SpinStepGraph.__new__(SpinStepGraph)
    graph.store = SimpleNamespace(device=torch.device("cpu"), _frozen_inputs=None)
    graph.layout, graph.sizes, graph.flags = {}, {}, {}
    batches = [{torch.float32: torch.tensor([float(i)]), torch.int64: torch.tensor([i])}
               for i in range(3)]
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (8 if mode=="budget" else 1024,2048))
    allocate = torch.empty
    def alloc(*args, **kwargs):
        if mode == "allocation" and kwargs["dtype"] == torch.int64:
            raise torch.cuda.OutOfMemoryError("fragmented")
        return allocate(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", alloc)
    output = list(graph.frozen_batches(iter(batches), 3, 16, mode != "single_pass"))
    for got, expected in zip(output, batches):
        for dtype in expected:
            torch.testing.assert_close(got[dtype], expected[dtype])
    if mode == "reuse":
        assert graph.store._frozen_inputs is not None
        again = list(graph.frozen_batches(iter(()), 3, 16, False))
        assert len(again)==3
        for got, cached in zip(again, output):
            assert got[torch.float32].data_ptr() == cached[torch.float32].data_ptr()
        assert list(graph.frozen_batches(iter(batches), 3, 8, False)) == batches
    else:
        assert graph.store._frozen_inputs is None
        assert all(x is y for x,y in zip(output,batches))


@pytest.mark.parametrize("real_edges", [0, 220, 250, 256])
def test_staged_padding_balances_isolated_self_edges(monkeypatch, real_edges):
    store = SimpleNamespace(_rc_r=4.0, _rc_a=3.0,
                            _DEVICE_KEYS=("pair_i_rad", "pair_j_rad"), _SPIN_DEVICE_KEYS=())
    totals = [np.array([3])] + [np.array([256])] * 3
    graph = SpinStepGraph(store, totals, 1, 4.0)
    edge = torch.arange(real_edges)
    batch = dict(N=3, pair_i_rad=edge % 3, pair_j_rad=(edge + 1) % 3,
                 has_e=True, has_f=True, has_v=True, has_m=True, has_tau=True)

    # Inspect the packed CPU layout on hosts with and without a CUDA device.
    allocate = torch.empty
    def host_empty(*args, **kwargs):
        kwargs.pop("pin_memory", None)
        return allocate(*args, **kwargs)
    monkeypatch.setattr(torch, "empty", host_empty)
    packed = graph.stage(batch)
    tails = []
    for key in ("pair_i_rad", "pair_j_rad"):
        dtype, offset, size, shape = graph.layout[key]
        indices = packed[dtype].narrow(0, offset, size).view(shape)
        torch.testing.assert_close(indices[:real_edges], batch[key])
        tails.append(indices[real_edges:])
    torch.testing.assert_close(tails[0], tails[1])
    counts = torch.bincount(tails[0], minlength=graph.atoms)
    assert len(counts) == graph.atoms and not counts[:batch["N"]].any()
    dummy = counts[batch["N"]:]
    assert dummy.max() - dummy.min() <= 1


@pytest.mark.parametrize("change", [None, "pair_i", "pair_j", "rij", "cutoff"])
def test_graph_only_shares_identical_spin_edges(change):
    from torchnep.train import StreamDataStore

    config, frame = _spin_frame()
    if change in ("pair_i", "pair_j", "rij"):
        key = change + "_spin"
        frame[key] = frame[key][::-1].copy()
    store = StreamDataStore([frame], torch.device("cpu"), torch.float32, config)
    graph = SpinStepGraph(store, [np.array([2])] * 4, 1, 3.5 if change == "cutoff" else 4.)
    assert graph.shared_edges == (change is None)
    graph.stage = lambda batch: batch
    packed = store._assemble_cpu([0], graph)
    ordinary = store._assemble_cpu([0])
    for prefix in ("pair_i", "pair_j", "rij"):
        spin = prefix + "_spin"
        assert (spin not in packed) == graph.shared_edges
        actual = packed[prefix + "_rad"] if graph.shared_edges else packed[spin]
        torch.testing.assert_close(actual, ordinary[spin])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
@pytest.mark.parametrize("oom", [False, True])
def test_parallel_frozen_sums_and_serial_retry(monkeypatch, oom):
    graph = SpinStepGraph.__new__(SpinStepGraph)
    slabs = {torch.float64: torch.arange(35, device="cuda", dtype=torch.float64)}
    graph.store = SimpleNamespace(device=torch.device("cuda"), _frozen_inputs=(16, {}, {}, {}, slabs))
    graph.direct_angular = True
    main = torch.cuda.current_stream()
    side_calls = []

    def replay(self, batch, step):
        if torch.cuda.current_stream() != main:
            side_calls.append(1)
            if oom and len(side_calls) == 3:
                raise torch.cuda.OutOfMemoryError("second graph does not fit")
        step(batch)

    monkeypatch.setattr(SpinStepGraph, "run", replay)
    total = torch.zeros(1, device="cuda", dtype=torch.float64)

    def evaluate(batch, destination):
        destination.add_(batch[torch.float64])

    assert graph.evaluate_cached_pair(35, 16, evaluate, total) == (not oom)
    if oom:
        assert total.item() == 0
        assert not graph.evaluate_cached_pair(35, 16, evaluate, total)
        for batch in graph.frozen_batches((), 35, 16, False):
            evaluate(batch, total)
    assert total.item() == sum(range(35))
    assert len(side_calls) == (3 if oom else 17)


def test_ordinary_graph_tracks_only_structural_edges():
    from torchnep.train import StreamDataStore

    config, frame = _spin_frame()
    config["spin_mode"] = 0
    frames = [dict(frame, energy=0., forces=np.ones((2, 3)))] * 65
    store = StreamDataStore(frames, torch.device("cpu"), torch.float64, config)
    batches = [list(range(i, min(i + 2, 65))) for i in range(0, 65, 2)]
    graph = SpinStepGraph.for_epoch(store, batches, 4.)
    assert graph.fits(store, batches)
    assert set(graph.edges) == {"rad", "ang"}
    graph._init_gpu_static()
    assert "spins" not in graph.static
    assert graph.static["forces"].shape == (graph.atoms, 3)
    assert not graph.fits(store, [[0, 1, 2]])


def test_compact_graph_routes_shuffled_batches_without_overflow(monkeypatch):
    counts = np.full(40, 1024)
    store = SimpleNamespace(n=40, n_energy=40, n_forces=0, n_virial=0, n_mforces=0,
                            n_tau=0, contrast_specs=None,
                            _nat=np.full(40, 31), _nrad=counts, _nang=counts.copy(),
                            _nspin=counts.copy(), _rc_r=4., _rc_a=3., device="cuda")
    store._nat[1] = 32
    store._nrad[2] = store._nang[3] = store._nspin[4] = 1280
    indices = [[i] for i in range(40)]
    store._nspin[4] = 1792
    assert SpinStepGraph.for_epoch(store, indices, 4.) is None
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda dev: 100)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (100, 1000))
    assert SpinStepGraph.for_epoch(store, indices, 4., compact=True) is None
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda dev: (900, 1000))
    graph = SpinStepGraph.for_epoch(store, indices, 4., compact=True)
    assert not graph.fits(store, indices)
    small = graph.compact
    assert small is not None
    assert graph.batch_graphs([[4], [0], [1], [3], [5], [2]]) == [
        graph, small, graph, graph, small, graph]
    store._nspin[4] = 4096
    assert SpinStepGraph.for_epoch(store, indices, 4., compact=True) is None
