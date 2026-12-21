# Copyright 2025 Yongchao Wu
# This file is part of the TorchNEP project.
# TorchNEP is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
# TorchNEP is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
# You should have received a copy of the GNU General Public License
# along with TorchNEP.  If not, see <http://www.gnu.org/licenses/>.

import os
from pathlib import Path
import socket
import subprocess
import sys

import numpy as np
import pytest
import torch

from torchnep import train_nep
from torchnep.data import parse_nep_in
from torchnep.model import NEPModel
from torchnep.nep import NEPCalculator
from torchnep.train import _q_scaler_reference


def _write_case(tmp_path):
    config = tmp_path / "nep.in"
    config.write_text(
        "type 1 Fe\n"
        "cutoff 3.5 3.5\n"
        "n_max 1 1\n"
        "basis_size 1 1\n"
        "l_max 2 0 0\n"
        "neuron 4\n"
        "model nep_spin\nspin_version 1\n"
        "spin_n_max 1\n"
        "spin_l_max 2\n"
        "spin_order 3\n"
        "spin_soc 1\n"
        "spin_cutoff 3.5\n"
        "lambda_e 0.1\n"
        "lambda_f 0.1\n"
        "lambda_v 0.1\n"
        "lambda_m 1\n"
        "lambda_tau 0.2\n"
        "batch 1\n"
        "eval_batch 1\n"
        "epoch 2\n"
        "lr 0.001\n"
        "stage2 1\n"
        "start_stage2 2\n"
        "stage2_lambda_m 0.5\n"
        "stage2_lambda_tau 0.1\n"
    )
    xyz = tmp_path / "train.xyz"
    xyz.write_text(
        "3\n"
        'Lattice="6 0 0 0 6 0 0 0 6" energy=-3 '
        'virial="0 0 0 0 0 0 0 0 0" '
        "Properties=species:S:1:pos:R:3:force:R:3:spin:R:3:mforce:R:3\n"
        "Fe 1 1 1 0 0 0 1 0 0 0.1 0 0\n"
        "Fe 2.2 1 1 0 0 0 0 1 0 0 0.1 0\n"
        "Fe 1.4 2 1.2 0 0 0 0 0 1 0 0 0.1\n"
        "3\n"
        'Lattice="6 0 0 0 6 0 0 0 6" energy=-2.7 '
        'virial="0.1 0 0 0 0.1 0 0 0 0.1" '
        "Properties=species:S:1:pos:R:3:force:R:3:spin:R:3:mforce:R:3\n"
        "Fe 1 1 1 0 0 0 0.9 0.1 0 0.05 0.02 0\n"
        "Fe 2.1 1.2 1 0 0 0 0.1 0.8 0.2 0 0.06 0.01\n"
        "Fe 1.2 2.1 1.3 0 0 0 0.2 0 0.8 0.01 0 0.07\n"
        "3\n"
        'Lattice="6 0 0 0 6 0 0 0 6" energy=-2.9 '
        'virial="-0.1 0 0 0 -0.1 0 0 0 -0.1" '
        "Properties=species:S:1:pos:R:3:force:R:3:spin:R:3:mforce:R:3\n"
        "Fe 1.2 1 1 0 0 0 0.8 0.2 0.1 0.07 0.01 0\n"
        "Fe 2.4 1.1 1 0 0 0 0.2 0.7 0.3 0 0.08 0.02\n"
        "Fe 1.3 2.3 1.5 0 0 0 0.1 0.2 0.8 0.02 0 0.09\n"
    )
    valid = tmp_path / "valid.xyz"
    valid.write_text(
        "3\n"
        'Lattice="6 0 0 0 6 0 0 0 6" energy=-2.85 '
        'virial="0.05 0 0 0 0.05 0 0 0 0.05" '
        "Properties=species:S:1:pos:R:3:force:R:3:spin:R:3:mforce:R:3\n"
        "Fe 1.1 1 1 0 0 0 0.7 0.2 0.1 0.04 0.01 0\n"
        "Fe 2.3 1.1 1 0 0 0 0.2 0.7 0.2 0 0.05 0.02\n"
        "Fe 1.3 2.2 1.4 0 0 0 0.1 0.1 0.9 0.02 0 0.06\n"
    )
    _mark_rotation_scan(xyz, "train-rotation")
    _mark_rotation_scan(valid, "valid-rotation", repeat_single=True)
    (tmp_path / "response.xyz").write_text(xyz.read_text())
    config.write_text(config.read_text() + "\nlambda_spin_response 0.1\n")
    return config, xyz, valid


def _mark_rotation_scan(path, group, repeat_single=False):
    """Add a minimal three-point controlled rotation scan to an XYZ."""
    lines = path.read_text().splitlines()
    blocks = []
    start = 0
    while start < len(lines):
        natoms = int(lines[start])
        stop = start + natoms + 2
        blocks.append(lines[start:stop])
        start = stop
    # A response group is one parent geometry under a controlled spin
    # rotation.  Clone the first structure even when the original smoke file
    # contains unrelated ordinary configurations.
    blocks = [list(blocks[0]) for _ in range(3)]
    coordinates = (-0.1, 0.0, 0.1)
    assert len(blocks) == len(coordinates)
    rendered = []
    for block, coordinate in zip(blocks, coordinates):
        header = block[1].replace(
            "Properties=",
            f"response_group={group} response_probe=rotation "
            f"response_coordinate={coordinate} Properties=",
        )
        rendered.extend([block[0], header])
        for atom, line in enumerate(block[2:]):
            fields = line.split()
            if atom == 1:
                fields[7:10] = [
                    f"{np.cos(coordinate):.16e}",
                    f"{np.sin(coordinate):.16e}",
                    "0.0",
                ]
            rendered.append(" ".join(fields))
    path.write_text("\n".join(rendered) + "\n")


@pytest.mark.skipif(not torch.cuda.is_available() or torch.version.hip is not None,
                    reason="requires NVIDIA CUDA graphs")
@pytest.mark.parametrize("fallback,spin", [(True, True), (False, True), (True, False)],
                         ids=["eager_epoch", "scalar_lr_change", "ordinary_nep"])
def test_training_graph_recapture(tmp_path, monkeypatch, fallback, spin):
    import importlib
    from torchnep import spin_ops

    if fallback and not spin_ops.available():
        pytest.skip("requires fused optimizer")
    monkeypatch.setattr(importlib.import_module("torchnep.train"), "_PROF", 1)
    monkeypatch.setenv("TORCHNEP_FUSED_OPT", "1" if fallback else "0")
    config, xyz, _ = _write_case(tmp_path)
    text = config.read_text().split("batch 1")[0] + "batch 2\neval_batch 8\nlr 0.001\n"
    if not spin:
        monkeypatch.setenv("TORCHNEP_GPU_RESIDENT", "1")
        text = "".join(line for line in text.splitlines(True)
                       if not line.startswith(("model ", "spin_", "lambda_m ", "lambda_tau ")))
    text += "epoch 3\n" if fallback else "epoch 2\nlr_scheduler step\nscheduler_patience 1\nscheduler_factor 0.5\n"
    config.write_text(text)
    lines = xyz.read_text().splitlines()[:5]
    lines[1] = lines[1].split("response_group=")[0] + "Properties=" + lines[1].split("Properties=")[1]
    frames = [lines] * 64
    if fallback:
        # Two monomers form a zero-edge batch only in epoch 2.
        for i in torch.randperm(64, generator=torch.Generator().manual_seed(9))[:2].tolist():
            frames[i] = ["1", lines[1], lines[2]]
    xyz.write_text("".join("\n".join(frame) + "\n" for frame in frames))
    out = tmp_path / "graph"
    train_nep(str(config), str(xyz), output_dir=str(out), device="cuda",
              use_compile=True, run_seed=7, restart=False, prediction_interval=0)
    log = (out / "output.log").read_text()
    assert log.count("replayed 30/32 CUDA training steps") == 2
    assert "step(s) skipped" not in log


def _assert_outputs(output):
    for name in (
        "nep_final.txt",
        "nep_average.txt",
        "mforce_train.out",
        "tau_train.out",
        "mforce_test.out",
        "tau_test.out",
    ):
        assert (output / name).stat().st_size > 0
    potential = (output / "nep_final.txt").read_text()
    assert potential.startswith("nep 1 Fe\nformat_version 1\nmodel nep_spin\n")
    baseline_line = next(
        line for line in potential.splitlines()
        if line.startswith("energy_reference ")
    )
    assert float(baseline_line.split()[1]) != 0.0
    values = np.loadtxt(output / "mforce_train.out")
    assert values.shape == (9, 6)
    assert np.isfinite(values).all()
    # Three validation frames require padding on two DDP ranks. Verify that
    # the real reference rows survive gathering.
    energy_test = np.loadtxt(output / "energy_test.out").reshape(-1, 2)
    force_test = np.loadtxt(output / "force_test.out").reshape(-1, 6)
    virial_test = np.loadtxt(output / "virial_test.out").reshape(-1, 18)
    mforce_test = np.loadtxt(output / "mforce_test.out").reshape(-1, 6)
    assert np.isfinite(energy_test[:, 1]).all()
    assert np.isfinite(force_test[:, 3:]).all()
    assert virial_test.shape == (3, 18)
    np.testing.assert_allclose(virial_test[:, 9:],
                               np.tile(np.diag([0.05] * 3).ravel() / 3, (3, 1)))
    assert np.isfinite(mforce_test[:, 3:]).all()
    header = (output / "loss.out").read_text().splitlines()[0]
    assert "response_loss" in header.split()


def test_gpumd_spin_scaler_reference_matches_c516(tmp_path):
    from torchnep.spin_schema import spin_radial_dct_basis
    config = tmp_path / "nep.in"
    config.write_text(
        "type 2 Fe Ni\ncutoff 4 4\nn_max 2 1\nbasis_size 1 2\nl_max 2 0 0\nneuron 3\n"
        "model nep_spin\nspin_version 1\nspin_n_max 1\nspin_l_max 1\nspin_order 2\nspin_soc 1\n"
        "spin_type Fe\n"
    )
    model = NEPModel(parse_nep_in(config))
    before = {name: value.clone() for name, value in model.state_dict().items()}
    c2, c3, spin = _q_scaler_reference(model, True)
    assert torch.count_nonzero(model.spin_descriptor.c_spin[1, 1]) > 0
    base = torch.from_numpy(spin_radial_dct_basis(2, 3, scale=1.0)).to(spin.c_spin)
    torch.testing.assert_close(spin.c_spin, base.expand_as(spin.c_spin), rtol=0.1, atol=0.05)
    # c2 and c3 preserve exact GPUMD MT19937 draws (seed 12345678).
    expected_c2_c3 = torch.tensor([
        [0.9810794592, 1.0004912615, -0.0081331665],
        [1.0077806711, 0.9894191027, 0.0104186954],
    ], dtype=c2.dtype)
    sampled = torch.stack([p.flatten()[[0, p.numel() // 2, -1]] for p in (c2, c3)])
    torch.testing.assert_close(sampled, expected_c2_c3, rtol=4e-7, atol=2e-7)
    for name, value in model.state_dict().items():
        assert torch.equal(value, before[name]), name


@pytest.mark.parametrize("input_scaler, api_scaler, expected_gpumd", [
    (None, None, False),
    (1, None, True),
    (1, False, False),
    (0, True, True),
])
def test_single_device_oc_training_smoke(tmp_path, input_scaler, api_scaler, expected_gpumd):
    config, xyz, valid = _write_case(tmp_path)
    output = tmp_path / "single"
    if input_scaler is not None:
        with config.open("a") as stream:
            stream.write(f"\nuse_gpumd_qscaler {input_scaler}\n")
    train_nep(
        str(config),
        str(xyz),
        output_dir=str(output),
        device="cpu",
        precision="float64",
        restart=False,
        use_swa=True,
        prediction_interval=0,
        run_seed=1,
        valid_file=str(valid),
        use_gpumd_qscaler=api_scaler,
    )
    _assert_outputs(output)
    log = (output / "output.log").read_text()
    assert "O3 curriculum" not in log
    assert "forces: analytical" in log
    assert "response data: 3 training frames, 3 validation frames" in log
    from torchnep.response_training import GENERATOR_CURVE_SCHEMA
    assert GENERATOR_CURVE_SCHEMA in log
    assert "use_gpumd_qscaler: descriptor coeffs" not in log
    assert ("using the GPUMD c516 Spin reference" in log) == expected_gpumd


def test_two_rank_oc_training_smoke(tmp_path):
    config, xyz, valid = _write_case(tmp_path)
    output = tmp_path / "sharded"
    driver = tmp_path / "run_ddp.py"
    driver.write_text(
        "import sys\n"
        "from torchnep import train_nep_sharded\n"
            "train_nep_sharded(\n"
            "    sys.argv[1], sys.argv[2], output_dir=sys.argv[3],\n"
            "    precision='float64', restart=False, prediction_interval=0,\n"
            "    use_swa=True,\n"
        "    run_seed=1, valid_file=sys.argv[4],\n"
        ")\n"
    )
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = (
        repo_root + os.pathsep + env["PYTHONPATH"]
        if env.get("PYTHONPATH") else repo_root
    )
    env["OMP_NUM_THREADS"] = "1"
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        master_port = str(sock.getsockname()[1])
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--node_rank=0",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={master_port}",
            str(driver),
            str(config),
            str(xyz),
            str(output),
            str(valid),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout
    _assert_outputs(output)
    log = (output / "output.log").read_text()
    from torchnep.response_training import GENERATOR_CURVE_SCHEMA
    assert GENERATOR_CURVE_SCHEMA in log
    assert "response data: 3 training frames, 3 validation frames" in log
    assert "use_gpumd_qscaler: disabled; using the model's descriptor coefficients" in log


def test_spin_wall_checkpoint_resume(tmp_path):
    config, xyz, _ = _write_case(tmp_path)
    text = config.read_text().replace("lambda_spin_response 0.1", "lambda_spin_response 0")
    config.write_text(text + "spin_wall auto 0.25 1  2 3\n")
    output = tmp_path / "model"

    def run(restart):
        train_nep(str(config), str(xyz), output_dir=str(output), device="cpu",
                  precision="float64", restart=restart, prediction_interval=0, run_seed=7)

    def wall_line():
        return next(line for line in (output / "nep_final.txt").read_text().splitlines()
                    if line.startswith("spin_wall "))

    run(False)
    initial_wall = wall_line()
    for epoch, wall in ((3, "spin_wall auto 10 99  2 3\n"), (4, "")):
        config.write_text(text.replace("epoch 2", f"epoch {epoch}") + wall)
        run(True)
        assert wall_line() == initial_wall

    config.write_text(text.replace("epoch 2", "epoch 5") + "spin_wall 0 0 0 0\n")
    with pytest.raises(ValueError, match="conflicts with the spin checkpoint"):
        run(True)


@pytest.mark.parametrize("source_name", ["checkpoint.pt", "nep_final.txt"])
def test_spin_wall_finetune_allows_wall_updates(tmp_path, source_name):
    config, xyz, _ = _write_case(tmp_path)
    base_text = config.read_text().replace("lambda_spin_response 0.1", "lambda_spin_response 0")
    config.write_text(base_text + "spin_wall 0 0  auto 0.5 2\n")
    base_out = tmp_path / "base"
    train_nep(str(config), str(xyz), output_dir=str(base_out), device="cpu",
              precision="float64", restart=False, prediction_interval=0, run_seed=7)

    def wall_line(out_dir):
        lines = [line for line in (out_dir / "nep_final.txt").read_text().splitlines()
                 if line.startswith("spin_wall ")]
        return lines[0] if lines else None

    initial_wall = wall_line(base_out)
    assert initial_wall is not None
    source = str(base_out / source_name)

    # Expanded dataset raises max Fe moment so spin_wall auto resolves to a larger bound.
    rows = xyz.read_text().splitlines()
    fields = rows[2].split()
    fields[7:10] = ["3.5", "0", "0"]
    rows[2] = " ".join(fields)
    expanded_xyz = tmp_path / "expanded.xyz"
    expanded_xyz.write_text("\n".join(rows) + "\n")

    auto_out = tmp_path / "ft_auto"
    train_nep(str(config), str(expanded_xyz), output_dir=str(auto_out), device="cpu",
              precision="float64", restart=False, finetune_from=source,
              prediction_interval=0, run_seed=11)
    assert wall_line(auto_out) == "spin_wall 0 0 4 2"
    assert wall_line(auto_out) != initial_wall

    # Explicit wall disable (on -> off) and re-enable (off -> on) both work on finetune_from.
    off_cfg = tmp_path / "off.in"
    off_cfg.write_text(base_text)
    off_out = tmp_path / "ft_off"
    train_nep(str(off_cfg), str(xyz), output_dir=str(off_out), device="cpu",
              precision="float64", restart=False, finetune_from=source,
              prediction_interval=0, run_seed=13)
    assert wall_line(off_out) is None

    on_cfg = tmp_path / "on.in"
    on_cfg.write_text(base_text + "spin_wall 0 0 4.2 10\n")
    on_out = tmp_path / "ft_on"
    train_nep(str(on_cfg), str(xyz), output_dir=str(on_out), device="cpu",
              precision="float64", restart=False, finetune_from=str(off_out / source_name),
              prediction_interval=0, run_seed=17)
    assert [float(x) for x in wall_line(on_out).split()[1:]] == [0.0, 0.0, 4.2, 10.0]

    # Real architecture mismatches must still be rejected on finetune_from.
    bad_cfg = tmp_path / "bad.in"
    bad_cfg.write_text(base_text.replace("neuron 4", "neuron 8") + "spin_wall 0 0 4.2 10\n")
    with pytest.raises(ValueError, match="architecture|neuron"):
        train_nep(str(bad_cfg), str(xyz), output_dir=str(tmp_path / "ft_bad"), device="cpu",
                  precision="float64", restart=False, finetune_from=source,
                  prediction_interval=0, run_seed=19)


@pytest.mark.parametrize("streamed", [False, True])
@pytest.mark.parametrize("auto_wall,use_gpumd_qscaler", [(False, False), (True, False), (True, True)])
def test_two_rank_spin_q_scaler_excludes_padding(tmp_path, streamed, auto_wall, use_gpumd_qscaler):
    """The DDP-only duplicate frame must not change spin RMS scaling."""
    if os.environ.get("TORCHNEP_TEST_DDP") != "1":
        pytest.skip("DDP test is local-only (set TORCHNEP_TEST_DDP=1)")

    config, xyz, valid = _write_case(tmp_path)
    text = config.read_text().replace("type 1 Fe", "type 3 O Fe Bi") + "\nspin_type Fe\n"
    if auto_wall:
        text = text.replace("lambda_spin_response 0.1", "lambda_spin_response 0")
        text += "spin_wall auto 0.25 1  auto 0.5 2\n"
        # Put independent extrema in two training frames and an outlier in validation.
        for data, changes in ((xyz, [(0, 2.0), (1, .75)]), (valid, [(0, 8.0)])):
            rows = data.read_text().splitlines()
            for frame, moment in changes:
                i = frame * 5 + 2
                fields = rows[i].split()
                fields[7:10] = [str(moment), "0", "0"]
                rows[i] = " ".join(fields)
            data.write_text("\n".join(rows) + "\n")
        # This fixture otherwise holds a repeated rotation group.
        valid_file = str(valid)
        high, low = [2.5], [.5]
    else:
        text += "spin_wall 0 0 0 0  .5 1 .95 2  0 0 0 0\n"
        valid_file = None
        high, low = [.95], [.5]
    if auto_wall:
        text += f"use_gpumd_qscaler {int(use_gpumd_qscaler)}\n"
    config.write_text(text)
    single = tmp_path / "single-spin"
    train_nep(
        str(config), str(xyz), output_dir=str(single), device="cpu",
        precision="float64", restart=False, prediction_interval=0,
        run_seed=7, slim_types=True, valid_file=valid_file,
        use_gpumd_qscaler=use_gpumd_qscaler,
    )

    sharded = tmp_path / "sharded-spin"
    driver = tmp_path / "run_spin_ddp.py"
    driver.write_text(
        "import sys\n"
        "from torchnep import train_nep_sharded\n"
        "train_nep_sharded(\n"
        "    sys.argv[1], sys.argv[2], output_dir=sys.argv[3],\n"
        "    precision='float64', restart=False, prediction_interval=0,\n"
        "    run_seed=int(sys.argv[5]), slim_types=True, valid_file=sys.argv[4] or None,\n"
        ")\n"
    )
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parents[1])
    env["PYTHONPATH"] = (
        repo_root + os.pathsep + env["PYTHONPATH"]
        if env.get("PYTHONPATH") else repo_root
    )
    env["OMP_NUM_THREADS"] = "1"
    env["TORCHNEP_STREAM_THRESHOLD"] = "0" if streamed else str(2**40)
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        master_port = str(sock.getsockname()[1])
    completed = subprocess.run(
        [
            sys.executable, "-m", "torch.distributed.run",
            "--nnodes=1", "--node_rank=0", "--nproc_per_node=2",
            "--master_addr=127.0.0.1", f"--master_port={master_port}",
            str(driver), str(config), str(xyz), str(sharded),
            valid_file or "", "8" if use_gpumd_qscaler else "7",
        ],
        cwd=tmp_path, env=env, text=True, stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT, timeout=120,
    )
    assert completed.returncode == 0, completed.stdout
    assert ("streamed shard loading" in completed.stdout) == streamed
    assert ("using the GPUMD c516 Spin reference" in completed.stdout) == use_gpumd_qscaler

    calc_single = NEPCalculator(single / "nep_final.txt", dtype=torch.float64)
    calc_sharded = NEPCalculator(sharded / "nep_final.txt", dtype=torch.float64)
    torch.testing.assert_close(calc_sharded.q_scaler, calc_single.q_scaler, rtol=2e-13, atol=2e-13)
    for calc in (calc_single, calc_sharded):
        assert calc.type_names == ["Fe"]
        assert calc.spin_wall_high_s == high and calc.spin_wall_high_k == [2.0]
        assert calc.spin_wall_low_s == low and calc.spin_wall_low_k == [1.0]
