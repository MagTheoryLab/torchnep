from types import SimpleNamespace

import pytest
import torch

from torchnep.cuda_step_graph import SpinStepGraph


def make_graph(device):
    graph = SpinStepGraph.__new__(SpinStepGraph)
    graph.store = SimpleNamespace(device=torch.device(device))
    graph.graph = None
    graph._allow_overlap = True
    graph._copy_stream = None
    graph.buffers = {dtype: torch.empty(8192, dtype=dtype, device=device)
                     for dtype in (torch.int64, torch.float32)}
    return graph


def test_ordinary_cpu_inputs_copy_without_a_transfer_stream():
    graph = make_graph("cpu")
    graph.graph = object()
    inputs = {key: torch.full_like(value, 7) for key, value in graph.buffers.items()}
    graph._copy_inputs(inputs)
    assert graph._copy_stream is None
    for key, buf in graph.buffers.items():
        assert torch.equal(buf, inputs[key])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_replayed_batches_keep_their_inputs_until_consumed():
    graph = make_graph("cuda")
    compute = torch.cuda.Stream()
    compute.wait_stream(torch.cuda.current_stream())
    copies = []
    with torch.cuda.stream(compute):
        for step in range(24):
            inputs = {key: torch.full(buf.shape, step, dtype=key, pin_memory=True) for key, buf in graph.buffers.items()}
            if step == 1:
                graph.graph = object()
            if step == 12:
                inputs = {key: buf.cuda(non_blocking=True) for key, buf in inputs.items()}
            graph._copy_inputs(inputs)
            if step == 0:
                assert graph._copy_stream is None
            for key, buf in graph.buffers.items():
                copies.append((step, buf.clone()))
    compute.synchronize()
    assert graph._copy_stream is not None
    assert len(graph._incoming) == len(graph.buffers)
    for step, buf in copies:
        assert torch.equal(buf.cpu(), torch.full(buf.shape, step, dtype=buf.dtype))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA streams")
def test_streaming_falls_back_when_the_extra_buffer_does_not_fit(monkeypatch):
    graph = make_graph("cuda")
    graph.graph = object()
    inputs = {key: torch.full(buf.shape, 11, dtype=key, pin_memory=True) for key, buf in graph.buffers.items()}
    def fail(*args, **kwargs):
        raise torch.cuda.OutOfMemoryError()
    monkeypatch.setattr(torch, "empty_like", fail)
    graph._copy_inputs(inputs)
    assert graph._copy_stream is None and not graph._allow_overlap
    for key, buf in graph.buffers.items():
        assert torch.equal(buf.cpu(), inputs[key])
