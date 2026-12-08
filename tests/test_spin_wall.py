# Copyright 2025 Yongchao Wu
# This file is part of the TorchNEP project.

import math

import numpy as np
import pytest
import torch

from torchnep.data import parse_nep_in
from torchnep.model import NEPModel, slim_model
from torchnep.nep import NEPCalculator
from torchnep.spin_schema import compute_spin_wall, read_nep_model, resolve_spin_walls, slim_type_config
from torchnep.train import StreamDataStore, preprocess_structures


DTYPE = torch.float64


def _write_input(path, extra="", types="3 Bi Fe O", spin_type="Fe"):
    lines = [
        f"type {types}",
        "cutoff 6 5",
        "n_max 2 2",
        "basis_size 4 4",
        "l_max 2 0 0",
        "neuron 6",
        "model nep_spin",
        "spin_version 1",
        "spin_order 2",
        "spin_n_max 1",
        "spin_l_max 2",
        "spin_soc 1",
        "spin_cutoff 6",
    ]
    if spin_type:
        lines.append(f"spin_type {spin_type}")
    if extra:
        lines.append(extra.strip())
    path.write_text("\n".join(lines) + "\n")


def test_spin_wall_parsing_shorthand_and_per_type(tmp_path):
    p = tmp_path / "nep.in"
    _write_input(p, "spin_wall 2.5 1.5 5.5 2.0")
    assert parse_nep_in(p)["_spin_wall_groups"] == [
        ((0, 0), (0, 0)), ((2.5, 1.5), (5.5, 2)), ((0, 0), (0, 0)),
    ]

    _write_input(p, "spin_wall 1.5 1.0 4.5 2.0  0.8 0.5 3.0 1.5",
                 types="2 Fe Ni", spin_type="Fe Ni")
    assert parse_nep_in(p)["_spin_wall_groups"] == [
        ((1.5, 1), (4.5, 2)), ((0.8, 0.5), (3, 1.5)),
    ]


@pytest.mark.parametrize(("line", "error"), [
    ("spin_wall", "one shared group"),
    ("spin_wall 0 0 auto 0.5", "requires a lower and an upper wall"),
    ("spin_wall 0 0 0 0  0 0 0 0", "one shared group"),
    ("spin_wall 0 0 auto 0.5 2  0 0 5.5 2  0 0 0 0", "active spin types"),
    ("spin_wall 4 1 4 2", "lower threshold must be below"),
    ("spin_wall 0 0 0 2", "positive threshold"),
    ("spin_wall auto -0.5 2 0 0", "finite non-negative"),
    ("spin_wall 0 0 nan 0", "finite non-negative"),
    ("spin_wall 0 0 5 1e-999", "finite non-negative"),
    ("spin_wall 0 0 1_000 1", "finite non-negative"),
    ("spin_wall 0 0 0 0\nspin_wall 0 0 0 0", "duplicate model input"),
    ("spin_wall_high 5.5 2", "unsupported O/C spin parameter"),
    ("spin_wall_low 2 1", "unsupported O/C spin parameter"),
])
def test_invalid_spin_wall_input(tmp_path, line, error):
    p = tmp_path / "nep.in"
    _write_input(p, line)
    with pytest.raises(ValueError, match=error):
        parse_nep_in(p)


def test_non_spin_rejects_wall(tmp_path):
    p = tmp_path / "nep.in"
    p.write_text("type 1 Fe\ncutoff 6 5\nspin_wall 0 0 5.5 2.0\n")
    with pytest.raises(ValueError, match="require model nep_spin"):
        parse_nep_in(p)


@pytest.mark.parametrize("wall", ["", "spin_wall 3.5 0 5.5 0", "spin_wall auto 0.5 0 0 0"])
def test_disabled_wall_roundtrips_as_no_wall(tmp_path, wall):
    input_file = tmp_path / "nep.in"
    _write_input(input_file, wall)
    model = NEPModel(parse_nep_in(input_file)).double()
    model_file = tmp_path / "nep.txt"
    model.save_nep_txt(model_file, 32, 32)
    assert "spin_wall" not in model_file.read_text()
    model.load_weights_from_nep_txt(model_file)


def test_spin_wall_small_thresholds_match_autograd():
    spins = torch.tensor([[0.0, 0.0, 0.0], [5e-13, 0.0, 0.0]],
                         dtype=torch.float64, requires_grad=True)
    zero = spins.new_tensor([0.0])
    e, f = compute_spin_wall(spins, torch.zeros(2, dtype=torch.long),
                             spins.new_tensor([1e-13]), spins.new_tensor([1e24]), zero, zero)
    assert e[0].item() == 0.0
    torch.testing.assert_close(f[:, 0], spins.new_tensor([0.0, -0.16]), rtol=1e-12, atol=0.0)
    torch.testing.assert_close(f, -torch.autograd.grad(e.sum(), spins)[0], rtol=1e-12, atol=0.0)

    spins = torch.tensor([[0.0, 0.0, 0.0], [5e-24, 0.0, 0.0]],
                         dtype=torch.float32, requires_grad=True)
    zero = spins.new_tensor([0.0])
    e, f = compute_spin_wall(spins, torch.zeros(2, dtype=torch.long),
                             zero, zero, spins.new_tensor([1e-23]), spins.new_tensor([1.0]))
    assert torch.isfinite(e).all()
    torch.testing.assert_close(f[:, 0], spins.new_tensor([0.0, 0.5625]))
    torch.testing.assert_close(f, -torch.autograd.grad(e.sum(), spins)[0])


def test_compute_spin_wall_math_derivatives_symmetry_and_zero_spin():
    hi_s = torch.tensor([0.0, 5.5, 0.0], dtype=DTYPE)
    hi_k = torch.tensor([0.0, 2.0, 0.0], dtype=DTYPE)
    lo_s = torch.tensor([0.0, 2.5, 0.0], dtype=DTYPE)
    lo_k = torch.tensor([0.0, 1.5, 0.0], dtype=DTYPE)
    atom_types = torch.tensor([0, 1, 1, 1, 1, 2], dtype=torch.long)

    # Fe atoms at: |s|=0, |s|=s_lo/sqrt(5) (peak low force), |s|=4.0 (inside), |s|=6.5 (above)
    peak_m = 2.5 / math.sqrt(5.0)
    spins = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [0.0, 0.0, 0.0],
            [peak_m * 0.6, -peak_m * 0.8, 0.0],
            [2.4, 3.2, 0.0],
            [0.0, 3.9, 5.2],
            [1.0, 2.0, 3.0],
        ],
        dtype=DTYPE,
        requires_grad=True,
    )

    e_wall, mf_wall = compute_spin_wall(spins, atom_types, hi_s, hi_k, lo_s, lo_k)
    grad_auto = torch.autograd.grad(e_wall.sum(), spins)[0]

    assert torch.isfinite(e_wall).all()
    assert torch.isfinite(mf_wall).all()
    assert torch.isfinite(grad_auto).all()
    torch.testing.assert_close(mf_wall, -grad_auto, rtol=1e-12, atol=1e-12)

    # Zero torque everywhere: s x mf_wall == 0
    torque = torch.cross(spins.detach(), mf_wall.detach(), dim=-1)
    torch.testing.assert_close(torque, torch.zeros_like(torque), rtol=0.0, atol=1e-12)

    # Inside [s_lo, s_hi] (atom 3, |s|=4.0) and inactive species (atoms 0, 5) are identically zero
    assert e_wall[0].item() == 0.0
    assert e_wall[3].item() == 0.0
    assert e_wall[5].item() == 0.0
    torch.testing.assert_close(mf_wall[3], torch.zeros(3, dtype=DTYPE), rtol=0.0, atol=0.0)

    # At |s|=0 (atom 1): smooth peak energy = k_lo * s_lo / 3, zero force
    assert math.isclose(e_wall[1].item(), 1.5 * 2.5 / 3.0, rel_tol=1e-12)
    torch.testing.assert_close(mf_wall[1], torch.zeros(3, dtype=DTYPE), rtol=0.0, atol=1e-12)

    # Peak low-wall force at s_lo / sqrt(5) (atom 2) equals (32 / (25 * sqrt(5))) * k_lo
    expected_peak_f = (32.0 / (25.0 * math.sqrt(5.0))) * 1.5
    assert math.isclose(torch.linalg.vector_norm(mf_wall[2]).item(), expected_peak_f, rel_tol=1e-12)

    # High-wall energy & force at |s|=6.5 (atom 4): excess = 1.0
    assert math.isclose(e_wall[4].item(), 2.0 / 3.0, rel_tol=1e-12)
    assert math.isclose(torch.linalg.vector_norm(mf_wall[4]).item(), 2.0, rel_tol=1e-12)
    # Restoring force points inward (opposite to spin)
    assert torch.dot(mf_wall[4], spins[4]).item() < 0.0

    # Time-reversal symmetry: E(-s) == E(s), M(-s) == -M(s)
    e_rev, mf_rev = compute_spin_wall(-spins.detach(), atom_types, hi_s, hi_k, lo_s, lo_k)
    torch.testing.assert_close(e_rev, e_wall.detach(), rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(mf_rev, -mf_wall.detach(), rtol=1e-12, atol=1e-12)


def test_spin_wall_model_cached_autograd_calculator_parity_and_roundtrip(tmp_path):
    torch.manual_seed(7)
    base_in = tmp_path / "base.in"
    wall_in = tmp_path / "wall.in"
    _write_input(base_in)
    _write_input(wall_in, "spin_wall 2.0 1.2 5.0 2.5")

    base_cfg = parse_nep_in(base_in)
    wall_cfg = parse_nep_in(wall_in)

    # Construct both sides of the FP64 comparison with full-precision angular constants.
    previous_dtype = torch.get_default_dtype()
    torch.set_default_dtype(DTYPE)
    try:
        base_model = NEPModel(base_cfg)
        wall_model = NEPModel(wall_cfg)
    finally:
        torch.set_default_dtype(previous_dtype)
    wall_model.load_state_dict(base_model.state_dict())

    # 3 Fe atoms: one below s_lo (|s|=1.0), one inside (|s|=3.5), one above s_hi (|s|=6.2)
    frame = {
        "natoms": 5,
        "species": ["Bi", "Fe", "Fe", "Fe", "O"],
        "positions": np.array(
            [
                [0.0, 0.0, 0.0],
                [2.1, 0.2, 0.1],
                [4.2, 0.3, -0.2],
                [1.1, 2.4, 0.5],
                [3.1, 1.9, 1.1],
            ],
            dtype=np.float64,
        ),
        "cell": np.diag([12.0, 12.0, 12.0]),
        "spins": np.array(
            [
                [0.0, 0.0, 0.0],
                [0.6, 0.8, 0.0],       # |s| = 1.0 < 2.0 (low wall active)
                [0.0, 2.1, 2.8],       # |s| = 3.5 in [2.0, 5.0] (wall == 0)
                [3.72, -4.96, 0.0],    # |s| = 6.2 > 5.0 (high wall active)
                [0.0, 0.0, 0.0],
            ],
            dtype=np.float64,
        ),
    }

    structs = preprocess_structures([frame], wall_cfg, dtype=np.float64, n_workers=1)
    store = StreamDataStore(structs, torch.device("cpu"), DTYPE, config=wall_cfg)
    batch = store.collate([0])
    batch["need_mforce"] = True
    batch["need_tau"] = True

    res_base = base_model.compute_properties_cached(batch, need_forces=True, need_virial=True)
    res_cached = wall_model.compute_properties_cached(batch, need_forces=True, need_virial=True)
    res_auto = wall_model.compute_properties(
        batch["rij_rad"], batch["rij_ang"],
        batch["pair_i_rad"], batch["pair_j_rad"],
        batch["pair_i_ang"], batch["pair_j_ang"],
        batch["atom_types"], batch["N"],
        batch["struct_idx"], batch["num_structures"],
        need_forces=True, need_virial=True,
        spins=batch["spins"], need_mforce=True, need_tau=True,
        rij_spin=batch["rij_spin"], pi_spin=batch["pair_i_spin"], pj_spin=batch["pair_j_spin"],
    )

    # Cached analytical path matches autograd path exactly
    for key in ("Ei", "Etot", "forces", "virial", "mforces", "tau"):
        torch.testing.assert_close(res_cached[key], res_auto[key], rtol=1e-11, atol=1e-11)

    # Atomic forces, virial, and spin torque are completely unaffected by the radial spin wall
    torch.testing.assert_close(res_cached["forces"], res_base["forces"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(res_cached["virial"], res_base["virial"], rtol=1e-12, atol=1e-12)
    torch.testing.assert_close(res_cached["tau"], res_base["tau"], rtol=1e-11, atol=1e-11)

    # In-envelope Fe atom (index 2) is unaffected; out-of-envelope atoms (1 and 3) receive wall terms
    torch.testing.assert_close(res_cached["Ei"][2], res_base["Ei"][2], rtol=0.0, atol=1e-12)
    torch.testing.assert_close(res_cached["mforces"][2], res_base["mforces"][2], rtol=0.0, atol=1e-12)
    assert res_cached["Ei"][1].item() > res_base["Ei"][1].item()
    assert res_cached["Ei"][3].item() > res_base["Ei"][3].item()

    # Round-trip save/load nep.txt & NEPCalculator parity
    base_txt = tmp_path / "base.txt"
    wall_txt = tmp_path / "wall.txt"
    base_model.save_nep_txt(base_txt, max_NN_radial=32, max_NN_angular=32)
    wall_model.save_nep_txt(wall_txt, max_NN_radial=32, max_NN_angular=32)

    assert "spin_wall" not in base_txt.read_text()
    wall_lines = [line for line in wall_txt.read_text().splitlines() if line.startswith("spin_wall")]
    assert wall_lines == ["spin_wall 0 0 0 0 2 1.2 5 2.5 0 0 0 0"]

    bad_txt = tmp_path / "bad.txt"
    for bad_line, error in (
        ("spin_wall 2 1.2 5 2.5", "four numeric values per element"),
        ("spin_wall auto 0 0 0 2 1.2 5 2.5 0 0 0 0", "only allowed in training"),
        (wall_lines[0] + "\nspin_wall_high 0 0 5 2.5 0 0", "mixed spin_wall"),
    ):
        bad_txt.write_text(wall_txt.read_text().replace(wall_lines[0], bad_line))
        with pytest.raises(ValueError, match=error):
            read_nep_model(bad_txt)

    split_path = tmp_path / "split.nep"
    split_path.write_text(wall_txt.read_text().replace(
        wall_lines[0], "spin_wall_low 0 0 2 1.2 0 0\nspin_wall_high 0 0 5 2.5 0 0"))
    assert read_nep_model(split_path)[0]["spin_wall"] == read_nep_model(wall_txt)[0]["spin_wall"]
    restored = NEPModel(wall_cfg).double()
    restored.load_weights_from_nep_txt(wall_txt)
    assert restored.architecture_signature() == wall_model.architecture_signature()
    assert restored.architecture_signature() != base_model.architecture_signature()

    with pytest.raises(ValueError, match="spin_wall"):
        base_model.load_weights_from_nep_txt(wall_txt)
    with pytest.raises(ValueError, match="spin_wall"):
        wall_model.load_weights_from_nep_txt(base_txt)

    args = frame["species"], frame["positions"], frame["cell"]
    bare = NEPCalculator(base_txt, dtype=DTYPE)
    bare_res = bare.compute(*args, spins=frame["spins"])
    torch.testing.assert_close(bare_res["energy"], res_base["Ei"])
    torch.testing.assert_close(bare_res["mforces"], res_base["mforces"])
    overlay = NEPCalculator(base_txt, dtype=DTYPE, spin_wall=(2.0, 1.2, 5.0, 2.5))
    calc = NEPCalculator(wall_txt, dtype=DTYPE)
    disabled = NEPCalculator(wall_txt, spin_wall=(0, 0, 0, 0)).compute(*args, spins=frame["spins"])
    for name in ("energy", "mforces", "forces", "virial"):
        torch.testing.assert_close(disabled[name], bare_res[name])
    for stiffness in (0, 2):
        with pytest.raises(ValueError, match="spin_wall auto is only allowed in training input"):
            NEPCalculator(wall_txt, spin_wall=(0, 0, "auto", 0.5, stiffness))
    calc_res = calc.compute(*args, spins=frame["spins"], return_components=True)
    calc_batch = calc.compute_batch(batch)
    torch.testing.assert_close(calc_res["energy"], res_cached["Ei"], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(calc_res["mforces"], res_cached["mforces"], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(calc_batch["Ei"], res_cached["Ei"], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(calc_batch["mforces"], res_cached["mforces"], rtol=1e-11, atol=1e-11)
    overlay_res = overlay.compute(*args, spins=frame["spins"])
    overlay_batch = overlay.compute_batch(batch)
    for name in ("energy", "mforces", "forces", "virial"):
        torch.testing.assert_close(overlay_res[name], calc_res[name], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(overlay_batch["Ei"], calc_batch["Ei"], rtol=1e-11, atol=1e-11)
    torch.testing.assert_close(overlay_batch["mforces"], calc_batch["mforces"], rtol=1e-11, atol=1e-11)

    # slim_model preserves per-type walls for kept elements
    slimmed = slim_model(wall_model, ["Fe", "O"])
    assert slimmed.spin_wall_high_s == [5.0, 0.0]
    assert slimmed.spin_wall_high_k == [2.5, 0.0]
    assert slimmed.spin_wall_low_s == [2.0, 0.0]
    assert slimmed.spin_wall_low_k == [1.2, 0.0]


@pytest.mark.parametrize("mixed", [False, True])
def test_spin_wall_auto_resolution(tmp_path, mixed):
    p = tmp_path / "auto.in"
    wall = ("0 0 0 0  auto 0.6 1.5  5.3 2  0 0  auto 0.5 2  auto 1 1  auto 1 1"
            if mixed else "auto 0.6 1.5 auto 0.5 2")
    _write_input(p, f"spin_wall {wall}", types="4 Bi Fe Ni Co", spin_type="Fe Ni Co")
    cfg = parse_nep_in(p)
    with pytest.raises(ValueError, match="spin_wall auto is only allowed in training input"):
        NEPModel(cfg)

    frames = [
        {"species": ["Bi", "Fe", "Ni"], "spins": [[9, 0, 0], [3, 0, 0], [0, 0.4, 0]]},
        {"species": ["Bi", "Fe", "Ni"], "spins": [[9, 0, 0], [0, 4.8, 0], [0, 0, 0.9]]},
    ]
    resolved = resolve_spin_walls(cfg, frames)
    assert resolved["spin_wall"] == pytest.approx([0, 0, 0, 0, 2.4, 1.5, 5.3, 2,
                                                  0, 0, 1.4, 2, 0, 0, 0, 0])
    slim_cfg = slim_type_config(cfg, ["Fe", "Ni"])
    assert resolve_spin_walls(slim_cfg, frames)["spin_wall"] == resolved["spin_wall"][4:12]

    model = NEPModel(resolved).double()
    out_txt = tmp_path / "auto.txt"
    model.save_nep_txt(out_txt, max_NN_radial=32, max_NN_angular=32)
    reread, _, _ = read_nep_model(out_txt)
    assert reread["spin_wall"] == resolved["spin_wall"]
    model.load_weights_from_nep_txt(out_txt)


def test_auto_wall_checks_order_after_resolution(tmp_path):
    p = tmp_path / "nep.in"
    _write_input(p, "spin_wall auto 0 1  2 1")
    with pytest.raises(ValueError, match="lower threshold must be below"):
        resolve_spin_walls(parse_nep_in(p), [{"species": ["Fe"], "spins": [[3, 0, 0]]}])


@pytest.mark.parametrize(("wall", "conflict"), [
    ("", False),
    ("spin_wall auto 100 99  5 2.5", False),
    ("spin_wall 2 1.2  5 2.5", False),
    ("spin_wall 0 0 0 0", True),
    ("spin_wall auto 0 0  5 2.5", True),
    ("spin_wall auto 0 1  5.1 2.5", True),
])
def test_restart_spin_wall_uses_saved_values(tmp_path, wall, conflict):
    p = tmp_path / "nep.in"
    _write_input(p, wall)
    cfg = parse_nep_in(p)
    saved = [0, 0, 0, 0, 2, 1.2, 5, 2.5, 0, 0, 0, 0]
    if conflict:
        with pytest.raises(ValueError, match="conflicts with the spin checkpoint"):
            resolve_spin_walls(cfg, saved=saved)
    else:
        assert resolve_spin_walls(cfg, saved=saved)["spin_wall"] == saved
    if "auto 100" in wall:
        saved[4:6] = [0, 0]
        assert resolve_spin_walls(cfg, saved=saved)["spin_wall"] == saved
