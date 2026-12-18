import pytest
import torch

from torchnep import ops, pair_contraction


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or not pair_contraction._has_native() or not hasattr(torch.library, "custom_op"),
                    reason="requires native NVIDIA CUDA ops")
@pytest.mark.parametrize("edges", [0, 1, 31, 32, 257, 4097])
def test_shared_projection_and_parameter_derivatives(edges):
    from torchnep.direct_projection import project
    gen = torch.Generator().manual_seed(37)
    pos = torch.rand(edges, 3, generator=gen) * 3.
    if edges:
        pos[0].zero_()
        pos[-1] = torch.tensor([6., 0., 0.])
    pair = torch.randint(81, (edges,), generator=gen)
    coeff = [torch.rand(9, 9, c, 9, generator=gen) - .5 for c in (5, 3)]
    basis, slope = ops.chebyshev_basis_and_deriv(pos.double().norm(dim=1), 6., 8)
    weights = [c.double().requires_grad_() for c in coeff]
    ref = [(w.flatten(0, 1)[pair] * t[:, None]).sum(2) for w in weights for t in (basis, slope)]
    gpu = [c.cuda().requires_grad_() for c in coeff]
    values = project(pos.cuda(), pair.cuda(), *gpu, 6.)[:4]
    upstream = [torch.rand(v.shape, generator=gen).sub(.5) for v in ref]
    adj = [u.cuda().requires_grad_() for u in upstream]
    grads = torch.autograd.grad(values, gpu, adj, retain_graph=True)
    oracle = torch.autograd.grad(ref, weights, [u.double() for u in upstream])
    for x, y in zip((*values, *grads), (*ref, *oracle)):
        torch.testing.assert_close(x.double().cpu(), y, rtol=1e-4, atol=5e-5)
    if edges == 257:
        first = torch.autograd.grad(values, gpu, adj, create_graph=True)
        mixed = torch.autograd.grad(sum(v.sum() for v in first), adj)
        for v, t in zip(mixed, (basis, slope, basis, slope)):
            torch.testing.assert_close(v.cpu().double(), t.sum(1, keepdim=True).expand_as(v),
                                       rtol=1e-4, atol=5e-5)


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or not pair_contraction._has_native() or not hasattr(torch.library, "custom_op"),
                    reason="requires native NVIDIA CUDA ops")
@pytest.mark.parametrize("edges", [0, 1, 15, 16, 257, 1025])
def test_angular_projection_geometry_and_parameter_derivatives(edges):
    from torchnep.direct_projection import project_angular
    gen = torch.Generator().manual_seed(17)
    rij = torch.randn(edges, 3, generator=gen, dtype=torch.double)
    if edges:
        rij[0] = torch.tensor([0., 0., 5.])
    pair = torch.randint(9, (edges,), generator=gen)
    weights = torch.randn(3, 3, 5, 9, generator=gen, dtype=torch.double, requires_grad=True)
    radius = rij.norm(dim=1)
    basis, slope = ops.chebyshev_basis_and_deriv(radius, 5., 8)
    harmonics = ops.angular_basis(*(rij / radius[:, None]).unbind(1), 4)
    coeff = weights.flatten(0, 1)[pair]
    ref = tuple((coeff * b[:, None, :]).sum(-1) for b in (basis, slope))
    cuda_weights = weights.detach().float().cuda().requires_grad_()
    values = project_angular(rij.float().cuda(), pair.cuda(), cuda_weights, 5.)
    adj = [torch.randn(v.shape, dtype=v.dtype, generator=gen) * .1 for v in ref]
    cuda_adj = [v.float().cuda().requires_grad_() for v in adj]
    dw, = torch.autograd.grad(values[:2], cuda_weights, cuda_adj, retain_graph=True)
    expected_dw, = torch.autograd.grad(ref, weights, adj)
    for actual, expected in zip((*values[:4], dw), (*ref, 1. / radius, harmonics, expected_dw)):
        torch.testing.assert_close(actual.double().cpu(), expected, rtol=2e-4, atol=5e-5)
    if edges == 257:
        dw, = torch.autograd.grad(values[:2], cuda_weights, cuda_adj, create_graph=True)
        w = torch.randn(weights.shape, generator=gen, dtype=weights.dtype)
        mixed = torch.autograd.grad(dw, cuda_adj, w.float().cuda())
        for actual, b in zip(mixed, (basis, slope)):
            expected = (w.flatten(0, 1)[pair] * b[:, None, :]).sum(-1)
            torch.testing.assert_close(actual.double().cpu(), expected, rtol=2e-4, atol=5e-5)
