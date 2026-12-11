import pytest
import torch

from torchnep import element_fit


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None
                    or not element_fit._HAS_TRITON or not hasattr(torch.library, "custom_op"),
                    reason="requires CUDA custom ops and Triton")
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
