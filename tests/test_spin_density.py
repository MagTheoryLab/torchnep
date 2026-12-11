import pytest
import torch

from torchnep import cuda_harmonics, spin_density


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or not hasattr(torch.library, "custom_op"), reason="requires NVIDIA CUDA and custom ops")
@pytest.mark.parametrize("edges,ordered", [(0, False), (1, False), (129, False), (1063, False), (0, True), (129, True)])
@pytest.mark.parametrize("native", [False, True])
def test_density_and_force_pullback_match_autograd(edges, ordered, native, monkeypatch):
    if native:
        from torch.utils.cpp_extension import CUDA_HOME
        if CUDA_HOME is None:
            pytest.skip("native density kernel requires a CUDA toolkit")
        cuda_harmonics._extension()
    else:
        monkeypatch.setattr(cuda_harmonics, "_EXTENSION", None)
    gen = torch.Generator(device="cuda").manual_seed(17 + edges)
    atoms = 23
    i, j = torch.randint(atoms, (2, edges), device="cuda", generator=gen)
    i[:edges // 3] = 0
    def values(*shape):
        return torch.randn(shape, device="cuda", generator=gen) * 0.2

    radial = values(edges, 3).requires_grad_()
    geometry, spin = values(edges, 9), values(atoms, 10)
    density_grad = values(atoms, 3, 9, 10).requires_grad_()
    if ordered:
        i = i.sort().values
    index = spin_density.center_map(i, atoms, ordered)
    inputs = (i, j, *index, radial, geometry, spin)
    density = spin_density.Density.apply(*inputs)
    actual = (density, *spin_density.Pullback.apply(*inputs, density_grad))

    r = radial.detach().double().requires_grad_()
    d = density_grad.detach().double().requires_grad_()
    y, s = geometry.double(), spin.double()[j]
    ref = (
        torch.zeros_like(d).index_add(0, i, torch.einsum("ec,eg,ep->ecgp", r, y, s)),
        torch.einsum("ecgp,eg,ep->ec", d[i], y, s),
        torch.einsum("ecgp,ec,ep->eg", d[i], r, s),
        torch.zeros_like(spin, dtype=r.dtype).index_add(
            0, j, torch.einsum("ecgp,ec,eg->ep", d[i], r, y)),
    )
    weights = [values(*t.shape) for t in actual]

    def loss(outputs):
        return sum((w * t).sum() for w, t in zip(weights, outputs))

    def close(result, expected):
        for a, b in zip(result, expected):
            torch.testing.assert_close(a.double(), b, rtol=1e-4, atol=5e-5)

    close(actual, ref)
    for create_graph in (False, True):
        g = torch.autograd.grad(loss(actual), (radial, density_grad),
                                create_graph=create_graph, retain_graph=True)
        oracle = torch.autograd.grad(loss(ref), (r, d), create_graph=create_graph, retain_graph=True)
        close(g, oracle)
    # Cross derivative tests the tensor fallback when a caller differentiates the VJP.
    cross = torch.autograd.grad(g[0].sum(), density_grad)
    reference_cross = torch.autograd.grad(oracle[0].sum(), d)
    close(cross, reference_cross)
