"""Parity & gradient tests for arbitrary-element FP32/FP64 fused CUDA ops."""

import pytest
import torch

from torchnep import (
    direct_projection,
    element_fit,
    magnetic_polynomial,
    oc_cuda_struct_center,
    ops,
    pair_contraction,
    spin_density,
    spin_ops,
    structural_angular,
)
from torchnep.train import StreamDataStore


CUDA_OK = (
    torch.cuda.is_available()
    and torch.version.hip is None
    and hasattr(torch.library, "custom_op")
)


def _skip_if_no_toolkit():
    from torch.utils.cpp_extension import CUDA_HOME
    if CUDA_HOME is None:
        pytest.skip("CUDA toolkit required")


def test_write_loss_grads_overwrites_unused_and_strided_gradients():
    a = torch.nn.Parameter(torch.ones(2, 3))
    b = torch.nn.Parameter(torch.ones(2))
    opt = torch.optim.Adam([a, b], amsgrad=True)
    fused = spin_ops.FusedClipAMSGrad(opt, [a, b], 1.)
    buf = fused.flat_grad
    x = torch.arange(6.).view(3, 2)
    fused.write_loss_grads((a.T * x).sum() + b.sum())
    torch.testing.assert_close(buf, torch.cat((x.T.flatten(), b.detach())))
    fused.write_loss_grads(a.square().sum())
    torch.testing.assert_close(buf, torch.tensor([2.] * 6 + [0., 0.]))
    assert fused.flat_grad is buf and a.grad is None and b.grad is None


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("types,channels,basis", [(10, 5, 9), (16, 5, 11), (4, 40, 12), (4, 80, 12)])
def test_pair_filter_and_paired_filter_multi_element(dtype, types, channels, basis):
    _skip_if_no_toolkit()
    g = torch.Generator(device="cuda").manual_seed(123 + types)
    edges = 4096
    b = torch.randn(edges, basis, device="cuda", dtype=dtype, generator=g)
    s = torch.randn(edges, basis, device="cuda", dtype=dtype, generator=g)
    pair = torch.randint(types * types, (edges,), device="cuda", generator=g)
    c = (torch.randn(types, types, channels, basis, device="cuda", dtype=dtype, generator=g) * 0.3).requires_grad_()
    c_ref = c.detach().clone().requires_grad_()

    out = pair_contraction.pair_filter(b, pair, c)
    ref = (c_ref.flatten(0, 1)[pair] * b[:, None, :]).sum(-1)
    rtol, atol = (1e-11, 1e-11) if dtype == torch.float64 else (1e-4, 2e-4)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)

    up = torch.randn_like(out)
    (gc,) = torch.autograd.grad((out * up).sum(), c)
    (gc_ref,) = torch.autograd.grad((ref * up).sum(), c_ref)
    torch.testing.assert_close(gc, gc_ref, rtol=rtol, atol=atol)

    # Paired filter
    v, dv = pair_contraction.paired_filter(b, s, pair, c)
    v_ref = (c_ref.flatten(0, 1)[pair] * b[:, None, :]).sum(-1)
    dv_ref = (c_ref.flatten(0, 1)[pair] * s[:, None, :]).sum(-1)
    torch.testing.assert_close(v, v_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(dv, dv_ref, rtol=rtol, atol=atol)

    up2 = torch.randn_like(dv)
    (gc2,) = torch.autograd.grad((v * up + dv * up2).sum(), c)
    (gc2_ref,) = torch.autograd.grad((v_ref * up + dv_ref * up2).sum(), c_ref)
    torch.testing.assert_close(gc2, gc2_ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("types,cs,cm,l_max", [(10, 5, 5, 4), (16, 4, 3, 2)])
def test_direct_radial_and_angular_multi_element(dtype, types, cs, cm, l_max):
    _skip_if_no_toolkit()
    g = torch.Generator(device="cuda").manual_seed(42 + types + l_max)
    edges = 2048
    cutoff = 6.0
    rij = torch.randn(edges, 3, device="cuda", dtype=dtype, generator=g) * 1.6
    # Ensure non-zero norms within cutoff
    norms = rij.norm(dim=-1, keepdim=True).clamp_min(0.4)
    rij = rij / norms * (0.8 + 4.8 * torch.rand(edges, 1, device="cuda", dtype=dtype, generator=g))
    pair = torch.randint(types * types, (edges,), device="cuda", generator=g)

    ws = (torch.randn(types, types, cs, 9, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()
    wm = (torch.randn(types, types, cm, 9, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()
    ws_r = ws.detach().clone().requires_grad_()
    wm_r = wm.detach().clone().requires_grad_()

    vs, ds, vm, dm, _ = direct_projection.project(rij, pair, ws, wm, cutoff)
    fk, fkp = ops.chebyshev_basis_and_deriv(rij.norm(dim=-1), cutoff, 8)
    vs_r = (ws_r.flatten(0, 1)[pair] * fk[:, None, :]).sum(-1)
    ds_r = (ws_r.flatten(0, 1)[pair] * fkp[:, None, :]).sum(-1)
    vm_r = (wm_r.flatten(0, 1)[pair] * fk[:, None, :]).sum(-1)
    dm_r = (wm_r.flatten(0, 1)[pair] * fkp[:, None, :]).sum(-1)

    rtol, atol = (1e-11, 1e-11) if dtype == torch.float64 else (2e-4, 3e-4)
    for a, b in ((vs, vs_r), (ds, ds_r), (vm, vm_r), (dm, dm_r)):
        torch.testing.assert_close(a, b, rtol=rtol, atol=atol)

    us, uds = torch.randn_like(vs), torch.randn_like(ds)
    um, udm = torch.randn_like(vm), torch.randn_like(dm)
    gws, gwm = torch.autograd.grad(
        (vs * us + ds * uds).sum() + (vm * um + dm * udm).sum(), (ws, wm))
    gws_r, gwm_r = torch.autograd.grad(
        (vs_r * us + ds_r * uds).sum() + (vm_r * um + dm_r * udm).sum(), (ws_r, wm_r), retain_graph=True)
    torch.testing.assert_close(gws, gws_r, rtol=rtol, atol=atol)
    torch.testing.assert_close(gwm, gwm_r, rtol=rtol, atol=atol)

    # Angular projection
    va, da, inv, blm, _ = direct_projection.project_angular(rij, pair, ws, cutoff, l_max)
    inv_r = 1.0 / rij.norm(dim=-1)
    blm_r = ops.angular_basis(rij[:, 0] * inv_r, rij[:, 1] * inv_r, rij[:, 2] * inv_r, l_max)
    torch.testing.assert_close(va, vs_r, rtol=rtol, atol=atol)
    torch.testing.assert_close(da, ds_r, rtol=rtol, atol=atol)
    torch.testing.assert_close(inv, inv_r, rtol=rtol, atol=atol)
    torch.testing.assert_close(blm, blm_r, rtol=rtol, atol=atol)
    (gwa,) = torch.autograd.grad((va * us + da * uds).sum(), ws)
    (gwa_r,) = torch.autograd.grad((vs_r * us + ds_r * uds).sum(), ws_r)
    torch.testing.assert_close(gwa, gwa_r, rtol=rtol, atol=atol)


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("species,D,H", [(10, 86, 60), (20, 64, 40)])
def test_element_fit_arbitrary_shape(dtype, species, D, H):
    _skip_if_no_toolkit()
    g = torch.Generator(device="cuda").manual_seed(99 + species)
    N = 512
    x = (torch.randn(N, D, device="cuda", dtype=dtype, generator=g) * 0.3).requires_grad_()
    types = torch.randint(species, (N,), device="cuda", generator=g)
    w = (torch.randn(species, D, H, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()
    b = (torch.randn(species, H, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()
    u = (torch.randn(species, H, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()

    e, f = element_fit.ElementFit.apply(x, types, w, b, u)

    xr, wr, br, ur = (t.detach().clone().requires_grad_() for t in (x, w, b, u))
    W0 = wr[types]
    h = torch.tanh((xr.unsqueeze(-1) * W0).sum(1) - br[types])
    er = (h * ur[types]).sum(-1)
    fr = (W0 * (ur[types] * (1.0 - h * h)).unsqueeze(1)).sum(-1)

    rtol, atol = (1e-11, 1e-11) if dtype == torch.float64 else (2e-4, 3e-4)
    torch.testing.assert_close(e, er, rtol=rtol, atol=atol)
    torch.testing.assert_close(f, fr, rtol=rtol, atol=atol)

    ae, af = torch.randn_like(e), torch.randn_like(f)
    grads = torch.autograd.grad((e * ae).sum() + (f * af).sum(), (x, w, b, u))
    refs = torch.autograd.grad((er * ae).sum() + (fr * af).sum(), (xr, wr, br, ur))
    for a, r in zip(grads, refs):
        torch.testing.assert_close(a, r, rtol=rtol, atol=atol)


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("spin_soc", [True, False])
@pytest.mark.parametrize("spin_n_max,l_max,order,N", [(2, 2, 2, 96), (4, 2, 2, 96), (2, 4, 3, 519)])
def test_spin_descriptor_fused_coupling_and_density(dtype, spin_soc, spin_n_max, l_max, order, N):
    _skip_if_no_toolkit()
    torch.manual_seed(7)
    E, T = 1200, 10
    desc = magnetic_polynomial.MagneticPolynomialDescriptor(
        spin_n_max=spin_n_max, spin_l_max=l_max, spin_order=order,
        spin_soc=spin_soc, basis_size_radial=8, cutoff_radial=6.0, num_types=T,
    ).to(dtype=dtype, device="cuda")

    pi = torch.randint(N, (E,), device="cuda").sort().values
    pj = torch.randint(N, (E,), device="cuda")
    at = torch.randint(T, (N,), device="cuda")
    rij = torch.randn(E, 3, device="cuda", dtype=dtype) * 1.5
    spins = torch.randn(N, 3, device="cuda", dtype=dtype)
    spins[:10].zero_()  # test zero-spin rows
    active = torch.ones(T, dtype=torch.bool, device="cuda")
    active[:2] = False
    scale = torch.ones(E, device="cuda", dtype=dtype)
    basis = desc.prepare_basis(rij, spins, scale, active[at].to(dtype))

    # Fused CUDA path
    q_fused, inter_fused = desc._contract(
        basis["fk"], basis["geometry"], basis["phi"], pi, pj, at, ordered=True)
    fp = (torch.randn_like(q_fused) * 0.2).requires_grad_()
    dr_fused, ds_fused = desc.pullback(fp, basis, inter_fused, pi, pj, at)

    # Pure PyTorch reference (monkeypatch fused coupling & spin_density off)
    orig_use = desc._use_fused_coupling
    orig_sup = spin_density.supported
    desc._use_fused_coupling = lambda d, p: False
    spin_density.supported = lambda *a, **kw: False
    try:
        fp_ref = fp.detach().clone().requires_grad_()
        q_ref, inter_ref = desc._contract(
            basis["fk"], basis["geometry"], basis["phi"], pi, pj, at, ordered=True)
        dr_ref, ds_ref = desc.pullback(fp_ref, basis, inter_ref, pi, pj, at)
    finally:
        desc._use_fused_coupling = orig_use
        spin_density.supported = orig_sup

    rtol, atol = (1e-11, 1e-11) if dtype == torch.float64 else (3e-4, 5e-4)
    torch.testing.assert_close(q_fused, q_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(dr_fused, dr_ref, rtol=rtol, atol=atol)
    torch.testing.assert_close(ds_fused, ds_ref, rtol=rtol, atol=atol)

    uq, udr, uds = torch.randn_like(q_fused), torch.randn_like(dr_fused), torch.randn_like(ds_fused)
    params = (fp, desc.c_spin, desc.weights, desc.center_mix)
    g_fused = torch.autograd.grad(
        (q_fused * uq).sum() + (dr_fused * udr).sum() + (ds_fused * uds).sum(), params)
    params_ref = (fp_ref, desc.c_spin, desc.weights, desc.center_mix)
    g_ref = torch.autograd.grad(
        (q_ref * uq).sum() + (dr_ref * udr).sum() + (ds_ref * uds).sum(), params_ref)
    for a, r in zip(g_fused, g_ref):
        torch.testing.assert_close(a, r, rtol=rtol, atol=atol)


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("n_max,l_max", [(4, 4), (3, 2), (5, 3)])
def test_structural_angular_general_fp64_fp32(dtype, n_max, l_max):
    _skip_if_no_toolkit()
    g = torch.Generator(device="cuda").manual_seed(55 + n_max * 10 + l_max)
    N, E, R = 64, 900, n_max + 1
    num_lm = l_max * (l_max + 2)
    pi = torch.randint(N, (E,), device="cuda", generator=g).sort().values
    rij = torch.randn(E, 3, device="cuda", dtype=dtype, generator=g) + 0.5
    inv = 1.0 / rij.norm(dim=-1)
    hat = rij * inv[:, None]
    blm = ops.angular_basis(hat[:, 0], hat[:, 1], hat[:, 2], l_max)
    w = (torch.randn(N, R, num_lm, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()
    gn = (torch.randn(E, R, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()
    gnp = (torch.randn(E, R, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()

    out = structural_angular.edge_force(pi, rij, inv, blm, w, gn, gnp, ordered=True)

    wr, gnr, gnpr = (t.detach().clone().requires_grad_() for t in (w, gn, gnp))
    wi = wr[pi]
    dblm = ops._compute_dblm_dhat(hat[:, 0], hat[:, 1], hat[:, 2], l_max)
    sc = (wi * (gnpr.unsqueeze(-1) * blm.unsqueeze(1))).sum((1, 2))
    f_gnp = (sc * inv)[:, None] * rij
    w_gn = (wi * gnr.unsqueeze(-1)).sum(1)
    t1 = (w_gn.unsqueeze(-1) * dblm).sum(1) * inv[:, None]
    hdot = (hat[:, None, :] * dblm).sum(-1)
    t2 = (w_gn * hdot).sum(1) * inv
    ref = f_gnp + t1 - t2[:, None] * hat

    rtol, atol = (1e-11, 1e-11) if dtype == torch.float64 else (3e-4, 5e-4)
    torch.testing.assert_close(out, ref, rtol=rtol, atol=atol)
    up = torch.randn_like(out)
    grads = torch.autograd.grad((out * up).sum(), (w, gn, gnp))
    refs = torch.autograd.grad((ref * up).sum(), (wr, gnr, gnpr))
    for a, r in zip(grads, refs):
        torch.testing.assert_close(a, r, rtol=rtol, atol=atol)


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("ordered", [True, False])
@pytest.mark.parametrize("n_max,l_max", [(4, 4), (3, 2)])
def test_angular_moments_fwd_bwd_matches_scatter(dtype, ordered, n_max, l_max):
    _skip_if_no_toolkit()
    g = torch.Generator(device="cuda").manual_seed(77 + n_max * 10 + l_max + int(ordered))
    N, E, R = 96, 1500, n_max + 1
    num_lm = l_max * (l_max + 2)
    pi = torch.randint(N, (E,), device="cuda", generator=g)
    if ordered:
        pi = pi.sort().values
    gn = (torch.randn(E, R, device="cuda", dtype=dtype, generator=g) * 0.3).requires_grad_()
    blm = torch.randn(E, num_lm, device="cuda", dtype=dtype, generator=g) * 0.4

    s = structural_angular.angular_moments(pi, gn, blm, N, ordered=ordered)
    gn_ref = gn.detach().clone().requires_grad_()
    gn_blm = gn_ref.unsqueeze(-1) * blm.unsqueeze(1)
    s_ref = torch.zeros(N, R, num_lm, device="cuda", dtype=dtype)
    s_ref.scatter_add_(0, pi[:, None, None].expand_as(gn_blm), gn_blm)

    rtol, atol = (1e-11, 1e-11) if dtype == torch.float64 else (2e-4, 2e-4)
    torch.testing.assert_close(s, s_ref, rtol=rtol, atol=atol)
    up = torch.randn_like(s)
    (g_actual,) = torch.autograd.grad((s * up).sum(), (gn,))
    (g_ref,) = torch.autograd.grad((s_ref * up).sum(), (gn_ref,))
    torch.testing.assert_close(g_actual, g_ref, rtol=rtol, atol=atol)


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("decoupled_wd", [True, False])
@pytest.mark.parametrize("use_flat_grad", [True, False])
def test_fused_clip_amsgrad_matches_pytorch(dtype, decoupled_wd, use_flat_grad):
    _skip_if_no_toolkit()
    torch.manual_seed(11)
    shapes = [(10, 86, 60), (10, 60), (10, 10, 5, 9), (28, 5)]
    p_fused = [torch.nn.Parameter(torch.randn(s, device="cuda", dtype=dtype) * 0.3) for s in shapes]
    p_ref = [torch.nn.Parameter(p.detach().clone()) for p in p_fused]
    cls = torch.optim.AdamW if decoupled_wd else torch.optim.Adam
    opt_f = cls(p_fused, lr=0.01, weight_decay=2e-5, amsgrad=True)
    opt_r = cls(p_ref, lr=0.01, weight_decay=2e-5, amsgrad=True)
    fused = spin_ops.FusedClipAMSGrad.maybe_create(opt_f, max_grad_norm=10.0)
    assert fused is not None
    fused.prepare_epoch(allocate_grads=True)

    acc_f = torch.zeros(2, dtype=torch.float64, device="cuda")
    acc_r = torch.zeros(2, dtype=torch.float64, device="cuda")
    n_bad = torch.zeros((), dtype=dtype, device="cuda")
    max_gn = torch.zeros((), dtype=dtype, device="cuda")

    for step in range(5):
        grads = [torch.randn_like(p) * (2.0 if step == 2 else 0.1) for p in p_fused]
        if step == 3:
            grads[0].fill_(float("nan"))  # test non-finite skip!
        metrics = torch.tensor([1.25 + step, 3.0], dtype=torch.float64, device="cuda")

        for pf, pr, g in zip(p_fused, p_ref, grads):
            pf.grad.copy_(g)
            pr.grad = g.clone()

        if use_flat_grad:
            fused.pack_grads()
        fused.step(n_bad, max_gn, use_flat_grad=use_flat_grad, acc_t=acc_f, metrics_t=metrics)

        gn_r = torch.nn.utils.clip_grad_norm_(p_ref, 10.0)
        if torch.isfinite(gn_r):
            opt_r.step()
            acc_r += metrics

    fused.sync_step_to_state()
    assert int(n_bad.item()) == 1
    rtol, atol = (1e-12, 1e-12) if dtype == torch.float64 else (1e-5, 1e-5)
    torch.testing.assert_close(acc_f, acc_r, rtol=rtol, atol=atol)
    for pf, pr in zip(p_fused, p_ref):
        torch.testing.assert_close(pf, pr, rtol=rtol, atol=atol)
        assert float(opt_f.state[pf]["step"].item()) == 4.0
        torch.testing.assert_close(opt_f.state[pf]["exp_avg"], opt_r.state[pr]["exp_avg"], rtol=rtol, atol=atol)
        torch.testing.assert_close(opt_f.state[pf]["exp_avg_sq"], opt_r.state[pr]["exp_avg_sq"], rtol=rtol, atol=atol)
        torch.testing.assert_close(opt_f.state[pf]["max_exp_avg_sq"], opt_r.state[pr]["max_exp_avg_sq"], rtol=rtol, atol=atol)


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
def test_gpu_resident_gather_matches_cpu_collate(dtype, monkeypatch):
    _skip_if_no_toolkit()
    import numpy as np
    rng = np.random.default_rng(7)
    frames = []
    for f in range(40):
        nat = int(rng.integers(4, 24))
        er = int(rng.integers(8, 80))
        ea = int(rng.integers(4, 40))
        frames.append({
            "natoms": nat,
            "atom_types": rng.integers(0, 10, size=nat, dtype=np.int64),
            "volume": float(rng.uniform(100.0, 500.0)),
            "pair_i_rad": np.sort(rng.integers(0, nat, size=er, dtype=np.int64)),
            "pair_j_rad": rng.integers(0, nat, size=er, dtype=np.int64),
            "rij_rad": rng.normal(size=(er, 3)).astype(np.float64),
            "pair_i_ang": np.sort(rng.integers(0, nat, size=ea, dtype=np.int64)),
            "pair_j_ang": rng.integers(0, nat, size=ea, dtype=np.int64),
            "rij_ang": rng.normal(size=(ea, 3)).astype(np.float64),
            "pair_i_spin": None, "pair_j_spin": None, "rij_spin": None,
            "energy": float(rng.normal()),
            "forces": rng.normal(size=(nat, 3)),
            "virial": rng.normal(size=(9,)),
            "spins": rng.normal(size=(nat, 3)),
            "mforces": rng.normal(size=(nat, 3)),
            "tau": rng.normal(size=(nat, 3)),
        })
        frames[-1]["pair_i_spin"] = frames[-1]["pair_i_rad"].copy()
        frames[-1]["pair_j_spin"] = frames[-1]["pair_j_rad"].copy()
        frames[-1]["rij_spin"] = frames[-1]["rij_rad"].copy()
    cfg = {
        "spin_mode": 1, "cutoff_radial": 6.0, "cutoff_angular": 5.0,
        "basis_size_radial": 8, "basis_size_angular": 8, "l_max": [4, 2, 0],
        "type_names": [f"E{i}" for i in range(10)],
    }
    monkeypatch.setenv("TORCHNEP_GPU_RESIDENT", "1")
    store_gpu = StreamDataStore(frames, torch.device("cuda"), dtype, cfg)
    assert store_gpu._gpu_resident
    monkeypatch.setenv("TORCHNEP_GPU_RESIDENT", "0")
    store_cpu = StreamDataStore(frames, torch.device("cuda"), dtype, cfg)
    assert not store_cpu._gpu_resident

    base = torch.randn(10, dtype=dtype)
    store_gpu.set_energy_reference(base)
    store_cpu.set_energy_reference(base)

    idx = [3, 17, 0, 29, 11, 5, 22]
    b_gpu = store_gpu.collate(idx)
    b_cpu = store_cpu.collate(idx)
    for k in (
        "atom_types", "struct_idx", "pair_i_rad", "pair_j_rad", "rij_rad",
        "pair_i_ang", "pair_j_ang", "rij_ang", "energy", "energy_residual",
        "natoms", "energy_mask", "energy_weight", "energy_loss_weight",
        "forces", "force_mask", "virial", "virial_mask", "volumes",
        "spins", "mforces", "mforce_mask", "tau", "tau_mask",
    ):
        torch.testing.assert_close(b_gpu[k], b_cpu[k], rtol=0, atol=0)

    # Identical real edges, distinct radial/spin padding radii.
    from torchnep.cuda_step_graph import SpinStepGraph
    totals = [a[idx].sum(keepdims=True) for a in
              (store_gpu._nat, store_gpu._nrad, store_gpu._nang, store_gpu._nspin)]
    graph = SpinStepGraph(store_gpu, totals, len(idx), 5.5, headroom=0.05)
    graph._init_gpu_static()
    store_gpu.gather_gpu_batch(idx, target_static=graph.static, radii=graph.radii,
                               shared_spin_edges=graph.shared_edges)
    for key in ("pair_i_spin", "pair_j_spin", "rij_spin"):
        torch.testing.assert_close(graph.static[key][:len(b_cpu[key])], b_cpu[key], rtol=0, atol=0)
    assert graph.static["rij_spin"][-1].tolist() == [5.5, 0., 0.]


@pytest.mark.skipif(not CUDA_OK, reason="requires NVIDIA CUDA")
@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("compute_virial", [True, False])
@pytest.mark.parametrize("ordered", [True, False])
def test_force_virial_scatter_fwd_bwd(dtype, compute_virial, ordered):
    _skip_if_no_toolkit()
    g = torch.Generator(device="cuda").manual_seed(91 + int(compute_virial) + 2 * int(ordered))
    N, Er, Ea = 80, 1203, 731
    pi_r = torch.randint(N, (Er,), device="cuda", generator=g)
    pj_r = torch.randint(N, (Er,), device="cuda", generator=g)
    pi_a = torch.randint(N, (Ea,), device="cuda", generator=g)
    pj_a = torch.randint(N, (Ea,), device="cuda", generator=g)
    if ordered:
        pi_r = pi_r.sort().values
        pi_a = pi_a.sort().values
    rij_r = torch.randn(Er, 3, device="cuda", dtype=dtype, generator=g)
    rij_a = torch.randn(Ea, 3, device="cuda", dtype=dtype, generator=g)
    gr = (torch.randn(Er, 3, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()
    ga = (torch.randn(Ea, 3, device="cuda", dtype=dtype, generator=g) * 0.2).requires_grad_()

    f_act, v_act = spin_ops.force_virial_scatter(
        pi_r, pj_r, rij_r, gr, pi_a, pj_a, rij_a, ga, N, compute_virial)

    gr_ref = gr.detach().clone().requires_grad_()
    ga_ref = ga.detach().clone().requires_grad_()
    f_ref, v_ref = ops.accumulate_forces_virial(
        N, pi_r, pj_r, rij_r, gr_ref, pi_a, pj_a, rij_a, ga_ref, dtype, rij_r.device)

    rtol, atol = (1e-11, 1e-11) if dtype == torch.float64 else (2e-4, 2e-4)
    torch.testing.assert_close(f_act, f_ref, rtol=rtol, atol=atol)
    if compute_virial:
        torch.testing.assert_close(v_act, v_ref, rtol=rtol, atol=atol)
    else:
        assert v_act is None

    uf = torch.randn_like(f_act)
    loss_a = (f_act * uf).sum()
    loss_r = (f_ref * uf).sum()
    if compute_virial:
        uv = torch.randn_like(v_act)
        loss_a = loss_a + (v_act * uv).sum()
        loss_r = loss_r + (v_ref * uv).sum()
    g_a = torch.autograd.grad(loss_a, (gr, ga))
    g_r = torch.autograd.grad(loss_r, (gr_ref, ga_ref))
    for a, r in zip(g_a, g_r):
        torch.testing.assert_close(a, r, rtol=rtol, atol=atol)
