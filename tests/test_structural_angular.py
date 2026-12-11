import pytest
import torch

from torchnep import ops, structural_angular


def test_lower_harmonic_map_matches_cartesian_derivatives():
    h = torch.randn(123, 3, generator=torch.Generator().manual_seed(43), dtype=torch.double)
    h[0].zero_()
    b = ops.angular_basis(*h.unbind(1), 4)
    b = torch.cat((b, torch.ones_like(b[:, :1])), 1)
    indices, factors = structural_angular._derivative_map()
    jacobian = (b[:, indices[:, :, :24].long()] * factors[None, :, :, :24]).sum(2).transpose(1, 2)
    expected = ops._compute_dblm_dhat(*h.unbind(1), 4)
    torch.testing.assert_close(jacobian, expected, rtol=1e-13, atol=1e-13)


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None or not structural_angular._HAS_TRITON,
    reason="requires CUDA and Triton",
)
@pytest.mark.parametrize("edges,ordered", [(0, False), (1, False), (7, False), (8, False), (259, False), (1025, False), (0, True), (259, True)])
def test_angular_edge_force_and_parameter_gradients(edges, ordered):
    rng = torch.Generator().manual_seed(43)

    def tensor(*shape):
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    centers = 31
    pi = torch.randint(centers, (edges,), generator=rng)
    if ordered:
        pi = pi.sort().values
    r = tensor(edges, 3)
    if edges:
        r[0].zero_()
    inv = r.norm(dim=1).clamp_min(0.1).reciprocal()
    h = r * inv[:, None]
    basis = ops.angular_basis(*h.unbind(1), 4)
    jac = ops._compute_dblm_dhat(*h.unbind(1), 4)
    radial, radial_prime = (tensor(edges, 5).requires_grad_() for _ in range(2))
    weights = tensor(centers, 5, 24).requires_grad_()
    site_weights = weights[pi]
    angular = ((site_weights * radial[:, :, None]).sum(1)[:, :, None] * jac).sum(1)
    scalar = (site_weights * radial_prime[:, :, None] * basis[:, None]).sum((1, 2))
    expected = scalar[:, None] * h + (angular - (angular * h).sum(1)[:, None] * h) * inv[:, None]
    pull = tensor(edges, 3)
    ref = torch.autograd.grad(expected, (weights, radial, radial_prime), pull)
    device_weights = tuple(
        v.detach().float().cuda().requires_grad_() for v in (weights, radial, radial_prime)
    )
    actual = structural_angular.edge_force(
        pi.cuda(), r.float().cuda(), inv.float().cuda(), basis.float().cuda(), *device_weights, ordered=ordered
    )
    gradients = torch.autograd.grad(actual, device_weights, pull.float().cuda())
    for value, target in zip((actual, *gradients), (expected, *ref)):
        torch.testing.assert_close(value.cpu().double(), target, rtol=2e-5, atol=5e-5)
