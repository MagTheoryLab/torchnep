import json
from pathlib import Path
import re

import numpy as np
import pytest
import torch

from torchnep.contrast import contrast_residual, select_contrasts
from torchnep.data import parse_nep_in
from torchnep.train import load_response_dataset, train_nep
from test_oc_spin_training_smoke import _write_case


def test_mixed_projection_and_derivative():
    z = torch.zeros
    direction = np.array([[0.0, -1.0, 0.0]])
    shear = np.array([[0.0, 0.5, 0.0], [0.5, 0.0, 0.0], [0.0, 0.0, 0.0]])
    specs = [(("j", "energy", w, 0.5, None, 4), 1) for w in (1, -1, -1, 1)]
    specs += [(("f", "force", w, 1, direction, 2), 1) for w in (-1, 1)]
    specs += [(("p", "pressure", w, 1, shear, 2), 1) for w in (-1, 1)]
    b = dict(
        contrasts=specs,
        forces=z(8, 3),
        energy=z(8),
        virial=z(8, 9),
        volumes=torch.full((8,), 2.0),
    )
    e = torch.tensor([11.0, 10.0, 10.0, 12.0, 0.0, 0.0, 0.0, 0.0])
    f = z(8, 3)
    f[5, 1] = 3
    v = z(8, 9)
    v[7, 1] = 8

    def residual(w):
        return contrast_residual(dict(Etot=w * e, forces=w * f, virial=w * v), b)

    w = torch.tensor(1.0, requires_grad=True)
    torch.testing.assert_close(residual(w), torch.tensor([6.0, -3.0, 2.0]) / 3**0.5)
    loss = residual(w).square().sum()
    torch.testing.assert_close(torch.autograd.grad(loss, w)[0], 2 * loss.detach())
    with pytest.raises(ValueError, match="incomplete"):
        contrast_residual(
            dict(Etot=e, forces=f, virial=v), dict(b, contrasts=specs[:-1])
        )


def write_contrast_case(tmp_path):
    config, xyz, _ = _write_case(tmp_path)
    config.write_text(
        config.read_text() + "spin_response_target contrast\njoint_rank4 1\n"
    )
    path = tmp_path / "response.xyz"
    lines = path.read_text().splitlines()
    output = []
    for obs in ("energy", "force", "pressure", "torque_slope"):
        for offset, w in [(0, -1), (10, 1)]:
            block = lines[offset : offset + 5].copy()
            block[1] = (
                block[1]
                .replace("response_probe=rotation", "response_probe=contrast")
                .replace("response_group=train-rotation", f"response_group=g-{obs}")
            )
            block[1] += (
                f" response_coefficient={w} response_observable={obs} response_scale=1.0"
            )
            if obs == "torque_slope":
                # Only the displaced coordinate changes between the two frames.
                fields = block[3].split()
                fields[1] = str(2.2 + 0.1 * w)
                fields[7:10] = ["1", "0", "0"]
                block[3] = " ".join(fields)
                block[1] = block[1].replace(f" response_coefficient={w} ", " ")
            if obs == "pressure":
                block[1] += ' response_tensor="0 .5 0 .5 0 0 0 0 0"'
            if obs in ("energy", "pressure"):
                block[1] = block[1].replace(":force:R:3", "").replace(":mforce:R:3", "")
                for i, line in enumerate(block[2:], 2):
                    fields = line.split()
                    block[i] = " ".join(fields[:4] + fields[7:10])
            output += block
    path.write_text("\n".join(output) + "\n")
    return config, xyz


def test_contrast_training_and_data_checks(tmp_path):
    config, xyz = write_contrast_case(tmp_path)
    cfg = parse_nep_in(str(config))
    fs, _ = load_response_dataset(cfg, str(xyz), None)
    assert len(fs) == 8
    assert "mforces" not in fs[0] and "forces" not in fs[0]
    for change, match in [
        (dict(response_coefficient=1.0), "coefficients"),
        (dict(positions=fs[0]["positions"] + 1), "geometry"),
    ]:
        pair = [dict(fs[0], **change), fs[1]]
        with pytest.raises(ValueError, match=match):
            select_contrasts(pair)
    multi = [dict(f, response_geometry="a") for f in fs[:2]] + [
        dict(
            f,
            response_geometry="b",
            positions=f["positions"] + 0.01,
            response_coefficient=-f["response_coefficient"],
        )
        for f in fs[:2]
    ]
    assert len(select_contrasts(multi)) == 4
    multi[1]["response_coefficient"], multi[3]["response_coefficient"] = (
        multi[3]["response_coefficient"],
        multi[1]["response_coefficient"],
    )
    with pytest.raises(ValueError, match="within each geometry"):
        select_contrasts(multi)
    train_nep(
        str(config),
        str(xyz),
        output_dir=str(tmp_path / "out"),
        precision="float64",
        device="cpu",
        use_compile=False,
        restart=False,
        run_seed=7,
        checkpoint_interval=1,
        prediction_interval=0,
    )
    checkpoint = torch.load(tmp_path / "out" / "checkpoint.pt", weights_only=False)
    assert checkpoint["loss_weights"]["response_target"] == "contrast"
    from torchnep.model import NEPModel

    initial = tmp_path / "initial.txt"
    NEPModel(cfg).double().save_nep_txt(str(initial), 100, 100)
    config.write_text(
        config.read_text()
        + "response_refine 1\nresponse_refine_steps 2\njoint_rank4 0\n"
    )
    fit = train_nep(
        str(config),
        str(xyz),
        output_dir=str(tmp_path / "refined"),
        finetune_from=str(initial),
        precision="float64",
        device="cpu",
        use_compile=False,
    )
    assert np.isfinite(fit["final_response"])


def test_profile_loss_trains_shape_and_resolves_zero():
    from torchnep.contrast import profile_residual

    y = torch.tensor([1.0, 3.0, 2.0], dtype=torch.double)

    def loss(p, kind="curve", tolerance=0.05):
        return profile_residual(p - y, y, 0.1, kind, tolerance).square().sum()

    assert loss(1.03 * y) < 1e-20
    assert loss(1.2 * y) > 0
    assert loss(y.flip(0)) > 0
    assert loss(-y, "vector") > loss(y, "vector")
    flat = torch.full_like(y, 2.0, requires_grad=True)
    (g,) = torch.autograd.grad(loss(flat), flat)
    assert loss(flat - 0.001 * g) < loss(flat)
    torch.testing.assert_close(
        loss(flat, tolerance=0), ((flat - y) / 0.1).square().mean()
    )
    for target in (torch.zeros_like(y), torch.ones_like(y)):
        p = torch.randn_like(y, requires_grad=True)
        f = lambda z: profile_residual(z - target, target, 0.1, "curve", 0.05)
        assert torch.autograd.gradcheck(f, (p,))


def test_profile_batching_and_gradient(tmp_path):
    from torchnep.response_training import (
        balanced_group_step_batches,
        configure_response_store,
        response_from_store,
    )
    from torchnep.train import (
        preprocess_structures,
        StreamDataStore,
        validate_response_group_disjoint,
    )
    from torchnep.model import NEPModel

    config, xyz = write_contrast_case(tmp_path)
    cfg = parse_nep_in(str(config))
    frames, _ = load_response_dataset(cfg, str(xyz), None)
    energy = [f for f in frames if f["response_observable"] == "energy"]
    inputs = []
    for i in range(3):
        for f in energy:
            inputs.append(
                dict(
                    f,
                    response_group=f"point{i}",
                    response_profile="strain",
                    response_profile_kind="curve",
                    response_gain_tolerance=0.05,
                    energy=f["energy"] + i * f["response_coefficient"] * 0.1,
                )
            )
    selected = select_contrasts(inputs)
    store = StreamDataStore(
        preprocess_structures(selected, cfg, dtype=np.float64, n_workers=1),
        torch.device("cpu"),
        torch.float64,
        config=cfg,
    )
    configure_response_store(store, cfg)
    assert len(set(store.response_group_ids)) == 1
    for step in balanced_group_step_batches(store.response_group_ids, 4):
        assert len(step[0][0]) == 6
    model = NEPModel(cfg).double()
    batch = store.collate(list(range(6)))
    loss = response_from_store(model, batch, store, "loop").square().sum()
    loss.backward()
    assert torch.isfinite(loss) and all(
        torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None
    )
    with pytest.raises(ValueError, match="incomplete response profile"):
        response_from_store(model, store.collate([0, 1]), store, "loop")
    with pytest.raises(ValueError, match="profiles shared"):
        validate_response_group_disjoint(
            selected, [dict(selected[0], response_group="other")]
        )


def test_calibrated_response_and_shared_gain():
    from torchnep.contrast import profile_residual

    def value(p, y):
        return profile_residual(p - y, y, 1.0, "calibrated", 0.2).square().sum()

    for y in ([0.], [.5], [-.5], [3.], [-20., 12.]):
        y = torch.tensor(y, dtype=torch.double)
        p = y.clone().requires_grad_()
        loss = value(p, y)
        assert loss == 0
        torch.testing.assert_close(torch.autograd.grad(loss, p)[0], torch.zeros_like(p))
        if torch.any(y):
            assert value(1.1 * y, y) < 1e-20
            assert value(-y, y) > 0
    y = torch.tensor([10., 11.], dtype=torch.double)
    assert value(torch.tensor([11., 10.]), y) > 0
    p = (-y).requires_grad_()
    assert torch.autograd.gradcheck(lambda p: value(p, y), (p,))


def test_force_complement_matches_explicit_residual(tmp_path):
    config, xyz = write_contrast_case(tmp_path)
    frames, _ = load_response_dataset(parse_nep_in(str(config)), str(xyz), None)
    pair = [f for f in frames if f["response_observable"] == "force"]
    n = pair[0]["natoms"]
    basis = np.eye(3*n)[:2]
    def select(b):
        return select_contrasts([dict(f, response_exclude_basis=b) for f in pair])
    with pytest.raises(ValueError, match="orthonormal"):
        select(2*basis)
    specs = [(f["contrast_spec"], n) for f in select(basis)]
    force = torch.arange(6*n, dtype=torch.double).reshape(-1, 3).requires_grad_()
    residual = contrast_residual(dict(forces=force), dict(contrasts=specs, forces=0*force))
    want = (force[n:] - force[:n]).flatten()
    expected = torch.cat((0*want[:2], want[2:])) / (3*n)**0.5
    torch.testing.assert_close(residual, expected)
    residual.square().sum().backward()
    assert torch.isfinite(force.grad).all()


def test_torque_slope_pair_gradient_and_sign():
    # A fixed z moment and an x field increasing with displacement give +y torque.
    spin = np.array([[0., 0., 2.], [0., 0., 0.]])
    frames = [
        dict(response_probe="contrast", response_group="phonon", response_scale=1.,
             response_observable="torque_slope", response_coordinate=h,
             natoms=2, species=["Fe", "O"], spins=spin, cell=np.eye(3),
             positions=np.array([[0., 0., 0.], [.5 + h, .5, .5]]),
             mforces=np.array([[1. + 3*h, 0., 0.], [0., 0., 0.]]))
        for h in (.01, -.01)
    ]
    selected = select_contrasts(frames, ["Fe"])
    batch = dict(contrasts=[(f["contrast_spec"], 2) for f in selected],
                 spins=torch.tensor(np.concatenate([spin, spin])),
                 mforces=torch.tensor(np.concatenate([f["mforces"] for f in frames])))
    gain = torch.tensor(0., dtype=torch.double, requires_grad=True)
    err = contrast_residual(dict(mforces=gain * batch["mforces"]), batch)
    torch.testing.assert_close(err, torch.tensor([0., -6., 0.], dtype=gain.dtype) / 3**.5)
    torch.testing.assert_close(torch.autograd.grad(err.square().sum(), gain)[0],
                               gain.new_tensor(-24.))
    for change, message in [(dict(response_coordinate=.01), "paired coordinates"),
                            (dict(spins=-spin), "fixed spins"),
                            (dict(positions=frames[0]["positions"]), "displaced positions"),
                            (dict(response_coefficient=1.), "coefficient")]:
        with pytest.raises(ValueError, match=message):
            select_contrasts([frames[0], dict(frames[1], **change)])


def _energy_contrast_frames(xyz, profile, groups, position_shift, energy_difference):
    """Build full-label pairs from the first and last angles of the smoke scan."""
    lines = xyz.read_text().splitlines()
    output = []
    for group in range(groups):
        for start, sign in ((0, -1), (10, 1)):
            block = lines[start:start + 5].copy()
            prefix = block[1].split(" response_group=", 1)[0]
            prefix = re.sub(r"energy=[^ ]+", f"energy={energy_difference if sign > 0 else 0}", prefix)
            properties = lines[start + 1].split("Properties=", 1)[1]
            block[1] = (f"{prefix} response_probe=contrast response_group={profile}-{group} "
                        f"response_profile={profile} response_observable=energy "
                        f"response_coefficient={sign} response_scale=1 Properties={properties}")
            fields = block[2].split()
            fields[1] = str(float(fields[1]) + position_shift + 0.05 * group)
            block[2] = " ".join(fields)
            output.extend(block)
    return "\n".join(output) + "\n"


@pytest.mark.parametrize("validation_difference", [0.0, 100.0])
def test_contrast_refinement_gates_serialized_model_on_holdout(tmp_path, validation_difference):
    from torchnep.model import NEPModel

    config, xyz = write_contrast_case(tmp_path)
    response = tmp_path / "response.xyz"
    response.write_text(_energy_contrast_frames(xyz, "response", 1, 0.1, 0.0))
    valid = tmp_path / "heldout.xyz"
    valid.write_text(_energy_contrast_frames(xyz, "heldout", 1, 0.2, validation_difference))
    config.write_text(config.read_text() + "response_refine 1\nresponse_refine_steps 2\njoint_rank4 0\n")
    model = NEPModel(parse_nep_in(config)).double()
    with torch.no_grad():
        for net in model.fitting_nets:
            for parameter in net.parameters():
                parameter.zero_()
    initial = tmp_path / "initial.txt"
    model.save_nep_txt(str(initial), 100, 100)
    out = tmp_path / "refined"
    result = train_nep(str(config), str(xyz), output_dir=str(out), finetune_from=str(initial),
                       valid_file=str(valid), precision="float64", device="cpu", use_compile=False)
    assert result["retention_pass"] and result["final_response"] == 0
    assert result["initial_valid_response"] == pytest.approx(validation_difference**2)
    assert result["final_valid_response"] == pytest.approx(validation_difference**2)
    passed = validation_difference == 0
    assert result["valid_response_pass"] is passed
    assert result["accepted"] is passed
    assert (out / "nep_refined_candidate.txt").exists()
    assert (out / "nep_final.txt").exists() is passed
    saved = json.loads((out / "refinement.json").read_text())
    assert saved["final_valid_response"] == result["final_valid_response"]


def test_ratio_split_keeps_whole_profiles_and_matches_export(tmp_path):
    from torchnep.data import (export_valid_split, grouped_validation_indices, index_xyz,
                               read_response_split_metadata, read_xyz)

    _, xyz = write_contrast_case(tmp_path)
    text = "".join(_energy_contrast_frames(xyz, name, 2, shift, 1.0)
                   for name, shift in (("a", 0.1), ("b", 0.4)))
    xyz.write_text(text)
    frames = read_xyz(xyz, spin_mode=1)
    idx = grouped_validation_indices(frames, 0.25, 7)
    offsets, _ = index_xyz(xyz)
    assert idx == grouped_validation_indices(read_response_split_metadata(xyz, offsets), 0.25, 7)
    assert len(idx) == 4
    heldout = {frames[i]["response_profile"] for i in idx}
    kept = {f["response_profile"] for i, f in enumerate(frames) if i not in idx}
    assert len(heldout) == 1 and heldout.isdisjoint(kept)
    _, exported_test, _, count = export_valid_split(str(xyz), 0.25, 7, str(tmp_path / "split"))
    assert count == len(idx)
    lines = text.splitlines(keepends=True)
    assert Path(exported_test).read_text() == "".join("".join(lines[5*i:5*(i+1)]) for i in idx)


def test_explicit_response_file_with_phase_energy(tmp_path):
    config, xyz = write_contrast_case(tmp_path)
    sidecar = tmp_path / "phase-references.xyz"
    blocks = (tmp_path / "response.xyz").read_text().splitlines()
    phase_a, phase_b = blocks[:5], blocks[5:10]
    for block in (phase_a, phase_b):
        block[1] = block[1].replace("observable=energy", "observable=phase_energy")
    phase_b[1] = phase_b[1].replace('Lattice="6 ', 'Lattice="7 ')
    fields = phase_b[2].split()
    fields[1] = str(float(fields[1]) + 0.15)
    phase_b[2] = " ".join(fields)
    sidecar.write_text("\n".join(phase_a + phase_b + blocks[10:]) + "\n")
    (tmp_path / "response.xyz").unlink()
    cfg = parse_nep_in(config)
    selected, _ = load_response_dataset(cfg, xyz, None, response_file=sidecar)
    phase = selected[:2]
    assert all(f["contrast_spec"][1] == "energy" for f in phase)
    assert not np.array_equal(phase[0]["positions"], phase[1]["positions"])
    assert not np.array_equal(phase[0]["cell"], phase[1]["cell"])
    mismatch = dict(phase[1], species=["O"] * phase[1]["natoms"])
    with pytest.raises(ValueError, match="identical species counts"):
        select_contrasts([phase[0], mismatch])
    with pytest.raises(ValueError, match="geometry"):
        select_contrasts([dict(f, response_observable="energy") for f in phase])

    out = tmp_path / "out"
    train_nep(str(config), str(xyz), output_dir=str(out), device="cpu",
              use_compile=False, restart=False, response_file=str(sidecar))
    saved = torch.load(out / "checkpoint.pt", weights_only=False)
    assert saved["valid_info"]["response"]["path"] == str(sidecar.resolve())


def test_huber_profile_scale_parity_and_reference_invariance():
    from torchnep.contrast import profile_residual

    scale = 0.02
    small = torch.tensor([-0.015, 0.0, 0.01, 0.02], dtype=torch.double)
    large = torch.tensor([-0.10, 0.01, 0.05, -0.02], dtype=torch.double)
    huge_ref = torch.tensor([20.0, -50.0, 100.0, -10.0], dtype=torch.double)
    zero_ref = torch.zeros_like(small)

    # Small errors (|e| <= scale) match vector loss identically regardless of reference size.
    for ref in (zero_ref, huge_ref):
        r_huber = profile_residual(small, ref, scale, "huber", 0.0)
        r_vec = profile_residual(small, ref, scale, "vector", 0.0)
        torch.testing.assert_close(r_huber.square().sum(), r_vec.square().sum())
        torch.testing.assert_close(r_huber, r_vec)

    # Large errors (|e| > scale) grow linearly as (2*|e|/scale - 1) / n, independent of reference.
    r_zero = profile_residual(large, zero_ref, scale, "huber", 0.0)
    r_huge = profile_residual(large, huge_ref, scale, "huber", 0.0)
    torch.testing.assert_close(r_zero, r_huge)
    x = large.abs() / scale
    expected = torch.where(x <= 1.0, x.square(), 2.0 * x - 1.0).mean()
    torch.testing.assert_close(r_huge.square().sum(), expected)

    # Bounded gradient in the linear tail and C1 continuity across |e| == scale.
    e_tail = torch.tensor([0.08, -0.25], dtype=torch.double, requires_grad=True)
    loss_tail = profile_residual(e_tail, huge_ref[:2], scale, "huber", 0.0).square().sum()
    (g_tail,) = torch.autograd.grad(loss_tail, e_tail)
    torch.testing.assert_close(g_tail, torch.tensor([1.0, -1.0], dtype=torch.double) / scale)

    eps = 1e-7
    for sign in (-1.0, 1.0):
        e_in = torch.tensor([sign * (scale - eps)], dtype=torch.double, requires_grad=True)
        e_out = torch.tensor([sign * (scale + eps)], dtype=torch.double, requires_grad=True)
        l_in = profile_residual(e_in, huge_ref[:1], scale, "huber", 0.0).square().sum()
        l_out = profile_residual(e_out, huge_ref[:1], scale, "huber", 0.0).square().sum()
        (g_in,) = torch.autograd.grad(l_in, e_in)
        (g_out,) = torch.autograd.grad(l_out, e_out)
        torch.testing.assert_close(l_in, l_out, rtol=1e-4, atol=1e-6)
        torch.testing.assert_close(g_in, g_out, rtol=1e-4, atol=1e-4)

    # Finite derivative at zero and full gradcheck across regimes.
    e_zero = torch.zeros(3, dtype=torch.double, requires_grad=True)
    l_zero = profile_residual(e_zero, huge_ref[:3], scale, "huber", 0.0).square().sum()
    (g_zero,) = torch.autograd.grad(l_zero, e_zero)
    torch.testing.assert_close(g_zero, torch.zeros_like(e_zero))
    e_mix = torch.tensor([-0.05, 0.0, 0.005, 0.04], dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(
        lambda e: profile_residual(e, huge_ref, scale, "huber", 0.0), (e_mix,)
    )


def test_mforce_and_mforce_site_contrasts_and_training(tmp_path):
    spin_a = np.array([[0.0, 0.0, 2.0], [0.0, 0.0, -2.0], [0.0, 0.0, 0.0]])
    spin_b = np.array([[0.2, 0.0, 1.99], [-0.2, 0.0, -1.99], [0.0, 0.0, 0.0]])
    pos = np.array([[0.0, 0.0, 0.0], [1.5, 0.0, 0.0], [0.75, 1.0, 0.0]])
    mf_a = np.array([[0.3, -0.1, 0.0], [-0.2, 0.4, 0.0], [0.0, 0.0, 0.0]])
    mf_b = np.array([[0.5, 0.2, 0.0], [-0.6, 0.1, 0.0], [0.0, 0.0, 0.0]])
    base = dict(natoms=3, species=["Fe", "Fe", "O"], positions=pos, cell=np.eye(3) * 5.0)

    # 1. Active-species unprojected mforce pair contrast excludes inactive O atom.
    pair_mf = [
        dict(base, response_probe="contrast", response_group="mf-diff",
             response_observable="mforce", response_scale=0.5, response_coefficient=-1.0,
             spins=spin_a, mforces=mf_a),
        dict(base, response_probe="contrast", response_group="mf-diff",
             response_observable="mforce", response_scale=0.5, response_coefficient=1.0,
             spins=spin_b, mforces=mf_b),
    ]
    sel_pair = select_contrasts(pair_mf, active_species=["Fe"])
    b_pair = dict(
        contrasts=[(f["contrast_spec"], 3) for f in sel_pair],
        mforces=torch.tensor(np.concatenate([mf_a, mf_b]), dtype=torch.double),
    )
    res_pair = contrast_residual(dict(mforces=torch.zeros_like(b_pair["mforces"])), b_pair)
    want_pair = -torch.tensor((mf_b[:2] - mf_a[:2]).reshape(-1), dtype=torch.double) / (0.5 * 6**0.5)
    torch.testing.assert_close(res_pair, want_pair)

    # 2. Multi-frame mforce with per-frame rotating response_mode (e.g. corner tangents).
    mode_a = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.0]])
    mode_b = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    rot_mf = [
        dict(pair_mf[0], response_group="mf-rot", response_mode=mode_a),
        dict(pair_mf[1], response_group="mf-rot", response_mode=mode_b),
    ]
    sel_rot = select_contrasts(rot_mf, active_species=["Fe"])
    b_rot = dict(
        contrasts=[(f["contrast_spec"], 3) for f in sel_rot],
        mforces=torch.tensor(np.concatenate([mf_a, mf_b]), dtype=torch.double),
    )
    pred_mf = (2.0 * b_rot["mforces"]).detach().requires_grad_()
    res_rot = contrast_residual(dict(mforces=pred_mf), b_rot)
    want_rot = torch.tensor([(np.sum(mf_b * mode_b) - np.sum(mf_a * mode_a)) / 0.5], dtype=torch.double)
    torch.testing.assert_close(res_rot, want_rot)
    assert torch.autograd.gradcheck(lambda m: contrast_residual(dict(mforces=m), b_rot), (pred_mf,))

    # 3. Single-frame mforce slope & mforce_site per-site tangential projections in Huber profiles.
    single_slope = [
        dict(base, response_probe="contrast", response_group="slope-a",
             response_profile="slopes", response_profile_kind="huber",
             response_observable="mforce", response_scale=0.2, response_coefficient=-1.0,
             response_mode=mode_a, spins=spin_a, mforces=mf_a),
        dict(base, response_probe="contrast", response_group="slope-b",
             response_profile="slopes", response_profile_kind="huber",
             response_observable="mforce", response_scale=0.2, response_coefficient=-1.0,
             response_mode=mode_b, spins=spin_b, mforces=mf_b),
    ]
    sel_slope = select_contrasts(single_slope, active_species=["Fe"])
    b_slope = dict(
        contrasts=[(f["contrast_spec"], 3) for f in sel_slope],
        mforces=torch.tensor(np.concatenate([mf_a, mf_b]), dtype=torch.double),
    )
    pred_s = (1.1 * b_slope["mforces"]).detach().requires_grad_()
    res_s = contrast_residual(dict(mforces=pred_s), b_slope)
    raw_errs = torch.tensor([-0.1 * np.sum(mf_a * mode_a), -0.1 * np.sum(mf_b * mode_b)], dtype=torch.double)
    # Both errors have |e| <= 0.2, so Huber matches vector exactly.
    torch.testing.assert_close(res_s.square().sum(), (raw_errs / 0.2).square().mean())
    assert torch.autograd.gradcheck(lambda m: contrast_residual(dict(mforces=m), b_slope), (pred_s,))

    site_frame = [
        dict(base, response_probe="contrast", response_group="wall-sites",
             response_profile="wall-prof", response_profile_kind="huber",
             response_observable="mforce_site", response_scale=1.0, response_coefficient=1.0,
             response_mode=mode_a, spins=spin_a, mforces=mf_a),
    ]
    sel_site = select_contrasts(site_frame, active_species=["Fe"])
    b_site = dict(
        contrasts=[(f["contrast_spec"], 3) for f in sel_site],
        mforces=torch.tensor(mf_a, dtype=torch.double),
    )
    pred_site = torch.zeros_like(b_site["mforces"]).requires_grad_()
    res_site = contrast_residual(dict(mforces=pred_site), b_site)
    want_site = -torch.tensor([mf_a[0, 0], mf_a[1, 1]], dtype=torch.double) / 2**0.5
    torch.testing.assert_close(res_site, want_site)
    assert torch.autograd.gradcheck(lambda m: contrast_residual(dict(mforces=m), b_site), (pred_site,))

    # 4. Validation checks for mforce / mforce_site.
    with pytest.raises(ValueError, match="requires response_mode"):
        select_contrasts([dict(base, response_probe="contrast", response_group="bad",
                               response_observable="mforce_site", response_scale=1.0,
                               response_coefficient=1.0, spins=spin_a, mforces=mf_a)])
    with pytest.raises(ValueError, match="inconsistent mforce_site mask"):
        mode_mismatch = np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
        select_contrasts([
            dict(site_frame[0], response_coefficient=-1.0),
            dict(site_frame[0], response_coefficient=1.0, response_mode=mode_mismatch),
        ])
    with pytest.raises(ValueError, match="nonzero finite"):
        select_contrasts([dict(site_frame[0], response_coefficient=0.0)])
    with pytest.raises(ValueError, match="summing to zero"):
        select_contrasts([dict(pair_mf[0], response_coefficient=1.0), pair_mf[1]])
    with pytest.raises(ValueError, match="magnetic sites"):
        select_contrasts(pair_mf, active_species=["Co"])

    # 5. End-to-end training smoke test with mforce + mforce_site + huber in response.xyz.
    config, xyz = write_contrast_case(tmp_path)
    lines = (tmp_path / "response.xyz").read_text().splitlines()
    # Grab two frames from the force contrast (which already include mforce columns).
    f0 = lines[10:15].copy()
    f1 = lines[15:20].copy()
    extra_blocks = []
    for grp, obs, prof, block_list in (
        ("g-mforce", "mforce", "p-mf", [(f0, -1), (f1, 1)]),
        ("g-mforce-site", "mforce_site", "p-mfs", [(f0, 1)]),
    ):
        for blk, coeff in block_list:
            b = blk.copy()
            b[1] = (
                b[1]
                .replace("response_group=g-force", f"response_group={grp}")
                .replace("response_observable=force", f"response_observable={obs}")
                .replace(f"response_coefficient=-1", f"response_coefficient={coeff}")
                .replace(f"response_coefficient=1", f"response_coefficient={coeff}")
                + f" response_profile={prof} response_profile_kind=huber"
            )
            if obs == "mforce_site":
                b[1] = b[1].replace(":mforce:R:3", ":mforce:R:3:response_mode:R:3")
                for row_i in range(2, len(b)):
                    vec = " 1 0 0" if row_i == 2 else " 0 0 0"
                    b[row_i] = b[row_i] + vec
            extra_blocks.extend(b)
    (tmp_path / "response.xyz").write_text("\n".join(lines + extra_blocks) + "\n")
    out = tmp_path / "out_mf"
    train_nep(
        str(config),
        str(xyz),
        output_dir=str(out),
        precision="float64",
        device="cpu",
        use_compile=False,
        restart=False,
        run_seed=11,
        checkpoint_interval=1,
        prediction_interval=0,
    )
    assert (out / "nep_final.txt").exists()
