"""Energy/mforce response contracts; trainer smoke runs on the target GPU."""
import os
import importlib
import subprocess
import sys

import pytest
import torch

from torchnep.response_training import response_residual
from torchnep.joint_update import physical_residual
from torchnep import train_nep
from test_oc_spin_training_smoke import _write_case
from torchnep.data import parse_nep_in, read_xyz
from torchnep.train import load_response_dataset


def test_energy_offset_and_huber_identity():
    torch.manual_seed(5)
    e = torch.randn(6, dtype=torch.float64, requires_grad=True)
    m = torch.randn(12, 3, dtype=torch.float64, requires_grad=True)
    batch = dict(energy=torch.randn(6, dtype=torch.float64),
                 natoms=torch.full((6,), 2), mforces=torch.randn_like(m),
                 spin_tangent=torch.randn_like(m),
                 struct_idx=torch.arange(6).repeat_interleave(2),
                 response_group_ids=torch.tensor([0, 0, 1, 1, 1, 1]),
                 num_structures=6)
    result = dict(Etot=e, mforces=m)
    r = response_residual(result, batch, "mforce")
    pred = (m * batch["spin_tangent"]).reshape(6, -1).sum(dim=1)
    ref = (batch["mforces"] * batch["spin_tangent"]).reshape(6, -1).sum(dim=1)
    expected = []
    for x, y in zip(pred.split([2, 4]), ref.split([2, 4])):
        scale = y.square().mean().sqrt()
        shape = torch.nn.functional.huber_loss((x - x.mean()) / scale, (y - y.mean()) / scale)
        mean = torch.nn.functional.huber_loss(x.mean() / scale, y.mean() / scale)
        expected.append(shape + 0.25 * mean)
    torch.testing.assert_close(r.square().sum(), torch.stack(expected).mean())
    energy = response_residual(result, batch, "energy", energy_scale=0.1)
    result["Etot"] = e + torch.tensor([3., 3., -9., -9., -9., -9.])
    torch.testing.assert_close(energy, response_residual(result, batch, "energy", energy_scale=0.1))
    r = response_residual(dict(Etot=batch["energy"], mforces=batch["mforces"]),
                          batch, "both")
    assert torch.isfinite(r).all() and r.square().sum() == 0
    assert torch.isfinite(torch.autograd.grad(energy.square().sum(), e)[0]).all()


@pytest.mark.parametrize("target", ["energy", "mforce", "both"])
def test_joint_response_trainer(tmp_path, target, monkeypatch):
    config, xyz, valid = _write_case(tmp_path)
    config.write_text(config.read_text()
                      + f"\njoint_rank4 1\n"
                      f"spin_response_target {target}\nspin_response_energy_scale 0.01\n")
    mod = importlib.import_module("torchnep.train")
    original = mod.optimizer_step
    checked = []
    def step(optimizer, model, batch, weights, backend, schedule, **kw):
        from torchnep.response_training import response_from_store
        import inspect
        expected = inspect.currentframe().f_back.f_locals["loss"].detach()
        actual = physical_residual(model, batch, weights, backend).square().sum()
        for rb, store, w in kw.get("responses", ()):
            actual = actual + w * response_from_store(model, rb, store, backend).square().sum()
        torch.testing.assert_close(actual.detach(), expected, rtol=1e-8, atol=1e-10)
        if kw.get("responses"):
            checked.append(True)
        return original(optimizer, model, batch, weights, backend, schedule, **kw)
    monkeypatch.setattr(mod, "optimizer_step", step)
    out = tmp_path / "out"
    train_nep(str(config), str(xyz), output_dir=str(out),
              device=os.environ.get("JOINT_TEST_DEVICE", "cpu"), precision="float64",
              use_compile=False, restart=False, run_seed=7,
              checkpoint_interval=1, prediction_interval=0)
    assert checked
    checkpoint = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert checkpoint["joint_rank4"]["refreshes"] >= 2


def test_energy_groups_and_input_contract(tmp_path):
    config, xyz, _ = _write_case(tmp_path)
    config.write_text(config.read_text() + "spin_response_target energy\n")
    cfg = parse_nep_in(str(config))
    frames, _ = load_response_dataset(cfg, str(xyz), None)
    assert len(frames) == 3
    assert not any(frame["spin_tangent"].any() for frame in frames)
    for invalid in ("spin_response_target junk", "spin_response_energy_scale 0",
                    "spin_response_energy_scale nan"):
        config.write_text(invalid+"\n")
        with pytest.raises(ValueError):
            parse_nep_in(str(config))


@pytest.mark.parametrize("target", ["energy", "both", "contrast"])
def test_ddp_response(tmp_path, target):
    if os.environ.get("TORCHNEP_TEST_DDP") != "1":
        pytest.skip("set TORCHNEP_TEST_DDP=1 to run two-rank training")
    if target == "contrast":
        from test_response_contrast import write_contrast_case
        config, xyz = write_contrast_case(tmp_path)
    else:
        config, xyz, _ = _write_case(tmp_path)
        config.write_text(config.read_text() +
                          f"joint_rank4 1\nspin_response_target {target}\n"
                          "spin_response_energy_scale 0.01\n")
    driver = tmp_path/"ddp.py"
    driver.write_text("""import sys
from torchnep import train_nep_sharded
train_nep_sharded(sys.argv[1], sys.argv[2], output_dir=sys.argv[3],
precision="float64", use_compile=False, restart=False, run_seed=7,
checkpoint_interval=1, prediction_interval=0)
""")
    result = subprocess.run([sys.executable, "-m", "torch.distributed.run",
                             "--standalone", "--nproc_per_node=2", str(driver),
                             str(config), str(xyz), str(tmp_path/"out")],
                            env=dict(os.environ, OMP_NUM_THREADS="1"),
                            capture_output=True, text=True, timeout=300)
    assert result.returncode == 0, result.stdout+result.stderr
    saved = torch.load(tmp_path/"out/checkpoint.pt", map_location="cpu", weights_only=False)
    assert saved["loss_weights"]["response_target"] == target
    assert saved["joint_rank4"]["refreshes"] >= 2


@pytest.mark.parametrize("leak", [False, True])
def test_streamed_ddp_contrast_ratio_validation(tmp_path, leak):
    if os.environ.get("TORCHNEP_TEST_DDP") != "1":
        pytest.skip("set TORCHNEP_TEST_DDP=1 to run two-rank training")
    from test_response_contrast import _energy_contrast_frames, write_contrast_case
    from torchnep.data import grouped_validation_indices

    config, xyz = write_contrast_case(tmp_path)
    profiles = [_energy_contrast_frames(xyz, name, 2, shift, 10.0)
                for name, shift in (("a", 0.1), ("b", 0.4))]
    response = tmp_path / "phase-reference.xyz"
    blocks = _energy_contrast_frames(xyz, "response", 1, 0.7, 0.0).splitlines()
    blocks[6] = blocks[6].replace('Lattice="6 ', 'Lattice="7 ')
    response.write_text("\n".join(blocks).replace(
        "response_observable=energy", "response_observable=phase_energy"
    ) + "\n")
    (tmp_path / "response.xyz").unlink()
    xyz.write_text("".join(profiles))
    frames = read_xyz(xyz, spin_mode=1)
    heldout = grouped_validation_indices(frames, 0.25, 7)
    if leak:
        # Strip the shared names so detection depends on the actual positions/spins.
        # Leak only the first group: the validation permutation puts its
        # two frames on rank 0, so rank 1 must receive the rejection.
        pair = "".join(profiles[heldout[0] // 4].splitlines(keepends=True)[:10])
        response.write_text(pair.replace("response_group=", "response_group=renamed-")
                            .replace("response_profile=", "response_profile=renamed-"))
    driver = tmp_path / "ddp.py"
    driver.write_text("""import sys
from torchnep import train_nep_sharded
train_nep_sharded(sys.argv[1], sys.argv[2], output_dir=sys.argv[3],
    precision="float64", use_compile=False, restart=False, run_seed=7,
    valid_ratio=.25, checkpoint_interval=1, prediction_interval=0, response_file=sys.argv[4])
""")
    out = tmp_path / "out"
    result = subprocess.run([sys.executable, "-m", "torch.distributed.run",
                             "--standalone", "--nproc_per_node=2", str(driver),
                             str(config), str(xyz), str(out), str(response)],
                            env=dict(os.environ, TORCHNEP_STREAM_THRESHOLD="0",
                                     CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1"),
                            capture_output=True, text=True, timeout=60)
    if leak:
        assert result.returncode != 0
        assert "response.xyz shares a structure/spin frame with validation" in result.stderr
        assert not (out / "nep_best.txt").exists()
        return
    assert result.returncode == 0, result.stdout + result.stderr
    assert "held out 4 frames for validation" in result.stdout
    assert "4 validation frames" in result.stdout
    header, *rows = (out / "loss.out").read_text().splitlines()
    last = dict(zip(header.lstrip("# ").split(), map(float, rows[-1].split())))
    assert last["response_loss_test"] == pytest.approx(100, rel=0.01)
    # Validation response dominates the ordinary validation terms for this fixture.
    assert last["loss"] >= 0.1 * last["response_loss_test"] - 1e-4
    ckpt = torch.load(out / "checkpoint.pt", map_location="cpu", weights_only=False)
    assert ckpt["best_valid_loss"] == pytest.approx(last["loss"], rel=1e-6)
    assert "validation_indices_sha256" in ckpt["valid_info"]
