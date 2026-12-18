import pytest
import torch

from torchnep import element_fit


@pytest.mark.skipif(not element_fit.available(), reason="requires native CUDA custom ops")
def test_fp32_tanh_slope_near_saturation():
    x = torch.tensor([[-4.125], [4.125]], device="cuda", dtype=torch.float32, requires_grad=True)
    types = torch.zeros(2, device="cuda", dtype=torch.long)
    u = x.new_ones(1, 1)
    energy, fp = element_fit.ElementFit.apply(x, types, u.unsqueeze(0), u * 0, u)
    # Unit weights expose the stored activation and its slope directly.
    slope = (1 - energy.double().square()).float()[:, None]
    dx, = torch.autograd.grad(energy.sum(), x)
    for actual in (fp, dx):
        torch.testing.assert_close(actual, slope, rtol=1e-6, atol=0)


@pytest.mark.skipif(not element_fit.available(),
                    reason="requires native CUDA custom ops")
@pytest.mark.parametrize("atoms", [1, 17, 592])
def test_element_energy_descriptor_gradient_and_parameter_adjoint(atoms):
    rng = torch.Generator(device="cuda").manual_seed(11 + atoms)
    types = torch.randint(5, (atoms,), generator=rng, device="cuda")
    inputs = [(torch.randn(shape, generator=rng, device="cuda") * .12).requires_grad_()
              for shape in ((atoms, 64), (9, 64, 30), (9, 30), (9, 30))]
    reference = [x.detach().double().requires_grad_() for x in inputs]
    x, w, b, u = reference
    z = torch.tanh(torch.bmm(x[:, None], w[types]).squeeze(1) - b[types])
    energy = (z * u[types]).sum(1)
    fp, = torch.autograd.grad(energy.sum(), x, create_graph=True)
    expected = (energy, fp)
    actual = element_fit.ElementFit.apply(inputs[0], types, *inputs[1:])
    upstream = [torch.randn_like(v) * .12 for v in actual]
    ref_grads = torch.autograd.grad(expected, reference, [v.double() for v in upstream], create_graph=True)
    grads = torch.autograd.grad(actual, inputs, upstream, retain_graph=True)
    for value, target in zip((*actual, *grads), (*expected, *ref_grads)):
        torch.testing.assert_close(value.double(), target, rtol=1e-4, atol=5e-5)
    if atoms == 17:
        higher = torch.autograd.grad(actual, inputs, upstream, create_graph=True)
        cross = torch.autograd.grad(higher[1].sum(), inputs[0])[0]
        ref_cross = torch.autograd.grad(ref_grads[1].sum(), reference[0])[0]
        torch.testing.assert_close(cross.double(), ref_cross, rtol=1e-4, atol=5e-5)
