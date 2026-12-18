from types import SimpleNamespace

import numpy as np
import pytest
import torch

from torchnep import pair_contraction
from torchnep.cuda_step_graph import SpinStepGraph


@pytest.mark.parametrize("distance,cutoff,eligible", [(0., 6., False), (1e-13, 6., False),
                                                     (1., 6., True), (1., 1e-13, False)])
def test_shared_radial_basis_preserves_spin_distance_clamp(distance, cutoff, eligible):
    store = SimpleNamespace(_same_spin_edges=True, _rc_r=cutoff, _rc_a=5.,
                            _rij_r_all=torch.tensor([[distance, 0., 0.]]))
    graph = SpinStepGraph(store, [np.array([1])] * 4, 1, cutoff)
    assert graph.share_radial == eligible


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or not hasattr(pair_contraction, "paired_filter") or not pair_contraction._has_native(),
                    reason="requires native CUDA custom ops")
@pytest.mark.parametrize("channels,edges", [(3, 0), (3, 1), (5, 15), (5, 16), (3, 257), (5, 4097)])
def test_paired_filters_project_and_differentiate_independent_coefficients(channels, edges):
    rng = torch.Generator().manual_seed(53)
    b, db = [torch.randn(edges, 9, generator=rng) for _ in range(2)]
    pair = torch.randint(81, (edges,), generator=rng)
    pair[:edges // 3] = 80
    coeff = torch.randn(9, 9, channels, 9, generator=rng)
    dv, ddv = [torch.randn(edges, channels, generator=rng) for _ in range(2)]
    original = coeff.double().requires_grad_()
    table = original.flatten(0, 1)[pair]
    expected = tuple((table * t.double()[:, None]).sum(2) for t in (b, db))
    reference, = torch.autograd.grad(expected, original, (dv.double(), ddv.double()))
    gpu = coeff.cuda().requires_grad_()
    outputs = pair_contraction.paired_filter(b.cuda(), db.cuda(), pair.cuda(), gpu)
    actual, = torch.autograd.grad(outputs, gpu, (dv.cuda(), ddv.cuda()))
    for x, y in zip((*outputs, actual), (*expected, reference)):
        torch.testing.assert_close(x.double().cpu(), y, rtol=1e-4, atol=5e-5)

    if edges == 15:
        v, d = pair_contraction.paired_filter(b.cuda(), db.cuda(), pair.cuda(), gpu)
        upstream = tuple(t.cuda().requires_grad_() for t in (dv, ddv))
        grad, = torch.autograd.grad((v, d), gpu, upstream, create_graph=True)
        sensitivities = torch.autograd.grad(grad.sum(), upstream)
        for actual_sensitivity, fixed_basis in zip(sensitivities, (b, db)):
            target = fixed_basis.sum(1, keepdim=True).expand(-1, channels)
            torch.testing.assert_close(actual_sensitivity.cpu(), target)
