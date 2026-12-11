"""CUDA coefficient gradients for repeated and absent ordered element pairs."""

import pytest
import torch

from torchnep import pair_contraction


def test_coefficient_gradient_is_differentiable_in_upstream():
    basis = torch.arange(27, dtype=torch.float64).reshape(3, 9)
    pair = torch.tensor([1, 1, 0])
    coeff = torch.ones(2, 2, 3, 9, dtype=basis.dtype, requires_grad=True)
    pull = torch.ones(3, 3, dtype=basis.dtype, requires_grad=True)
    projected = pair_contraction.PairContraction.apply(basis, pair, coeff)
    grad, = torch.autograd.grad(projected, coeff, pull, create_graph=True)
    sensitivity, = torch.autograd.grad(grad.sum(), pull)
    torch.testing.assert_close(sensitivity, basis.sum(-1, keepdim=True).expand_as(pull))


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or not hasattr(torch.library, "custom_op"), reason="native NVIDIA CUDA required")
@pytest.mark.parametrize("channels", [3, 5])
def test_pair_coeff_grad(channels):
    rng = torch.Generator().manual_seed(17)
    for edges in (0, 1, 255, 256, 257, 8093):
        pair = torch.randint(81, (edges,), generator=rng)
        pair[:edges // 3] = 80
        basis = torch.randn(edges, 9, generator=rng)
        upstream = torch.randn(edges, channels, generator=rng)
        expected = torch.zeros(81, channels, 9, dtype=torch.float64)
        expected.index_add_(0, pair, upstream.double()[:, :, None] * basis.double()[:, None, :])
        actual = pair_contraction._coeff_grad(basis.cuda(), upstream.cuda(), pair.cuda(), 9)
        torch.testing.assert_close(actual.cpu().double().view_as(expected), expected,
                                   rtol=2e-4, atol=5e-5)
