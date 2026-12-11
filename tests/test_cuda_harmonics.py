"""Independent polynomial reference for fused harmonic VJP/double backward."""
import pytest
import torch

from torchnep.cuda_harmonics import fused_harmonics
from torchnep.spin_tables import HARMONICS
from torchnep import ops


def _reference(xyz, lmax):
    columns = [[] for _ in range((lmax + 1)**2)]
    for component, x, y, z, c in HARMONICS:
        if component < len(columns):
            columns[component].append(c * xyz[...,0]**x * xyz[...,1]**y * xyz[...,2]**z)
    return torch.stack([sum(column) for column in columns], -1)


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('lmax', range(5))
@pytest.mark.parametrize('dtype', [torch.float32,torch.float64])
@pytest.mark.parametrize('structural', [False,True])
def test_harmonic_forward_vjp_double_backward(monkeypatch,lmax,dtype,structural):
    if structural and lmax == 0:
        pytest.skip('structural basis starts at L1')
    torch.manual_seed(11)
    # Noncontiguous inputs, a launch tail, zero spins and unnormalized vectors.
    x = torch.randn(3,129,device='cuda',dtype=dtype).T.requires_grad_()
    with torch.no_grad():
        x[0] = 0
    width = (lmax+1)**2-int(structural)
    g = torch.randn(129,width,device='cuda',dtype=dtype,requires_grad=True)
    h = torch.randn_like(x)

    def evaluate(fn):
        q = fn(x,lmax)
        dx, = torch.autograd.grad((q*g).sum(),x,create_graph=True)
        second = (torch.autograd.grad((dx*h).sum(),(g,x),allow_unused=True)
                  if dx.requires_grad else (None,None))
        dg, dxx = (torch.zeros_like(ref) if value is None else value
                   for value, ref in zip(second,(g,x)))
        return q, dx, dg, dxx

    actual = evaluate(lambda xyz, order: fused_harmonics(xyz,order,structural))
    with monkeypatch.context() as patch:
        patch.setenv('TORCHNEP_CUDA_HARMONICS','0')
        expected = evaluate(lambda xyz, order: ops.angular_basis(*xyz.unbind(-1),order)
                            if structural else _reference(xyz,order))
    for name, value, ref in zip(('q','vjp','jvp','hvp'),actual,expected):
        error = (value-ref).abs()
        print(f'structural={structural} L={lmax} {dtype} {name}: max_abs={error.max().item():.3e} '
              f'rms={error.square().mean().sqrt().item():.3e}')
        torch.testing.assert_close(value,ref,rtol=2e-12 if dtype==torch.float64 else 2e-5,
                                   atol=2e-11 if dtype==torch.float64 else 2e-4)
    empty = fused_harmonics(x[:0],lmax,structural)
    assert empty.shape == (0,width)
    assert torch.autograd.grad(empty.sum(),x)[0].count_nonzero() == 0


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA required')
@pytest.mark.parametrize('structural',[False,True])
def test_harmonic_gradcheck_and_gradgradcheck(structural):
    x = torch.randn(4,3,device='cuda',dtype=torch.float64,requires_grad=True)
    fn = lambda xyz: fused_harmonics(xyz,4,structural)
    assert torch.autograd.gradcheck(fn,(x,),fast_mode=True)
    assert torch.autograd.gradgradcheck(fn,(x,),fast_mode=True)


@pytest.mark.parametrize('lmax',range(1,5))
def test_structural_monomial_tables_against_tensor_reference(lmax):
    from torchnep.cuda_harmonics import _tables
    xyz = torch.randn(19,3,dtype=torch.float64)
    c, powers, offsets = _tables(xyz,lmax,True)
    terms = c * xyz[:,None,:].pow(powers[None,:,:]).prod(-1)
    actual = torch.stack([terms[:,a:b].sum(-1) for a,b in zip(offsets[:-1],offsets[1:])],-1)
    expected = ops.angular_basis(*xyz.unbind(-1),lmax)
    torch.testing.assert_close(actual,expected,rtol=2e-12,atol=2e-11)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("rows,lmax,structural", [(0, 0, False), (513, 2, False), (513, 4, True)])
def test_cached_cartesian_jacobian_covers_each_row_and_channel(dtype, rows, lmax, structural):
    from torchnep.cuda_harmonics import harmonic_basis_and_derivatives

    xyz = torch.randn(rows, 3, dtype=dtype, generator=torch.Generator().manual_seed(17))
    if rows:
        xyz[0].zero_()
    expected = harmonic_basis_and_derivatives(xyz, lmax, structural)
    actual = harmonic_basis_and_derivatives(xyz.cuda(), lmax, structural)
    tolerance = 2e-5 if dtype == torch.float32 else 2e-11
    for got, ref in zip(actual, expected):
        torch.testing.assert_close(got.cpu(), ref, atol=tolerance, rtol=tolerance)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("lmax", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_projected_jacobian_matches_coordinate_ad(lmax, dtype):
    from torchnep.cuda_harmonics import harmonic_basis_and_derivatives

    # Include zero, clamped, exactly at the clamp and ordinary type-scaled edges.
    rows = torch.tensor([[0, 0, 0], [2e-13, 0, 0], [1e-12, 0, 0],
                         [1, -2, 3], [-2, 1, 1]], device="cuda", dtype=dtype)
    scale = rows.new_tensor([1., 2., 1., .75, 1.5])
    scaled = rows * scale[:, None]
    norm = scaled.norm(dim=-1)
    distance = norm.clamp_min(1e-12)
    values, jac = harmonic_basis_and_derivatives(
        scaled / distance[:, None], lmax, projection=(scale/distance, (norm >= 1e-12).to(dtype)))

    def reference(row, scale):
        r = row * scale
        return _reference(r / r.norm().clamp_min(1e-12), lmax)

    ref = torch.vmap(reference)(rows, scale)
    grad = torch.vmap(torch.func.jacrev(reference))(rows, scale)
    tolerance = dict(atol=2e-5, rtol=3e-6) if dtype == torch.float32 else dict(atol=2e-12, rtol=2e-12)
    torch.testing.assert_close(values, ref, **tolerance)
    # Compare dimensionless angular derivatives, including at the clamp.
    torch.testing.assert_close(jac * distance[:, None, None], grad * distance[:, None, None], **tolerance)
    empty = rows[:0]
    v, g = harmonic_basis_and_derivatives(empty, lmax, projection=(scale[:0], scale[:0]))
    assert v.shape == (0, (lmax+1)**2) and g.shape == (*v.shape, 3)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_fused_l2_inputs_match_coordinate_and_site_jacobians():
    from torch.func import jacfwd, vmap
    from torchnep.cuda_harmonics import _extension

    r = torch.tensor([[0., 0., 0.], [0.7, -1.1, 0.2], [0., 1., 0.]], device="cuda")
    spins = torch.tensor([[0., 0., 0.], [0.2, 0.3, 1.4], [2., 0., 1.]], device="cuda")
    types = torch.tensor([0, 0, 1], device="cuda")
    active = torch.tensor([True, False], device="cuda")
    values = _extension().spin_inputs_l2(r, spins, types, active)

    def direction(v):
        return _reference(v / v.norm().clamp_min(1e-12), 2)

    def site(v, mask):
        s = v * mask
        h = _reference(s, 2)
        return torch.cat((h[:4], s.square().sum().reshape(1), h[4:]))

    rd, sd, masks = r.double(), spins.double(), active[types].double()
    inv = rd.norm(dim=1).clamp_min(1e-12).reciprocal()
    expected = (inv, rd * inv[:, None], vmap(direction)(rd), vmap(jacfwd(direction))(rd),
                vmap(site)(sd, masks), vmap(jacfwd(site))(sd, masks))
    for got, ref in zip(values, expected):
        torch.testing.assert_close(got.double(), ref, rtol=2e-5, atol=3e-6)
    empty = _extension().spin_inputs_l2(r[:0], spins[:0], types[:0], active)
    assert all(t.numel() == 0 for t in empty)
