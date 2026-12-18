"""Tests for pure-training-side SOC regularization (dual-pillar defense)."""

import ast
import copy
import json
import math
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys

import numpy as np
import pytest
import torch

from torchnep import spin_ops, spin_schema
from torchnep.data import parse_nep_in, read_xyz, validate_soc_rotation_every
from torchnep.magnetic_polynomial import MagneticPolynomialDescriptor
from torchnep.model import NEPModel
from torchnep.nep import NEPCalculator
from torchnep.response_refine import refine_response
from torchnep.train import (
    StreamDataStore,
    _apply_extra_decoupled_wd,
    _batch_objective,
    _make_optimizer,
    _soc_rotation_hinge_loss,
    _soc_rotation_step_indices,
    compute_q_scaler,
    load_soc_rotation_dataset,
    preprocess_structures,
    sample_so3_matrices,
    train_nep,
)


REPO_ROOT = Path(__file__).resolve().parents[1]
SOC_TRAIN_KEYS = (
    "soc_init_scale",
    "soc_qscaler_cap",
    "weight_decay_soc",
    "lambda_soc_rotation",
    "soc_deadzone_mev",
    "soc_rotation_file",
    "soc_rotation_every",
)


def _find_free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _rotation_matrix(axis: np.ndarray, angle: float) -> np.ndarray:
    u = np.asarray(axis, dtype=np.float64)
    u = u / np.linalg.norm(u)
    ux, uy, uz = u
    k = np.array([[0.0, -uz, uy], [uz, 0.0, -ux], [-uy, ux, 0.0]], dtype=np.float64)
    c, s = math.cos(angle), math.sin(angle)
    return c * np.eye(3) + s * k + (1.0 - c) * np.outer(u, u)


def _write_xyz(path: Path, frames):
    lines = []
    for f in frames:
        lat = " ".join(f"{float(v):.10f}" for v in np.asarray(f["cell"]).reshape(9))
        parts = [f'Lattice="{lat}"']
        has_e = "energy" in f
        has_f = "forces" in f
        has_mf = "mforces" in f
        has_v = "virial" in f
        cols = ["species:S:1", "pos:R:3", "spins:R:3"]
        if has_f:
            cols.append("forces:R:3")
        if has_mf:
            cols.append("mforces:R:3")
        parts.append("Properties=" + ":".join(cols))
        if has_e:
            parts.append(f"energy={float(f['energy']):.12f}")
        if has_v:
            vir = " ".join(f"{float(v):.10f}" for v in np.asarray(f["virial"]).reshape(9))
            parts.append(f'virial="{vir}"')
        for k in ("response_group", "response_profile", "response_probe", "response_coordinate"):
            if k in f:
                parts.append(f"{k}={f[k]}")
        lines.append(str(len(f["species"])))
        lines.append(" ".join(parts))
        for i, sp in enumerate(f["species"]):
            row = [sp]
            row.extend(f"{float(v):.10f}" for v in f["positions"][i])
            row.extend(f"{float(v):.10f}" for v in f["spins"][i])
            if has_f:
                row.extend(f"{float(v):.10f}" for v in f["forces"][i])
            if has_mf:
                row.extend(f"{float(v):.10f}" for v in f["mforces"][i])
            lines.append(" ".join(row))
    path.write_text("\n".join(lines) + "\n")


def _cubic_cell_edges(n_side=2, a=2.86, rc=4.2, rng=None, noise_pos=0.04):
    """Build a distorted periodic bcc-like supercell with neighbor pairs inside rc."""
    rng = np.random.default_rng(17) if rng is None else rng
    cell = np.diag([n_side * a, n_side * a, n_side * a]).astype(np.float64)
    pos = []
    for ix in range(n_side):
        for iy in range(n_side):
            for iz in range(n_side):
                for basis in ((0.0, 0.0, 0.0), (0.5, 0.5, 0.5)):
                    pos.append([(ix + basis[0]) * a, (iy + basis[1]) * a, (iz + basis[2]) * a])
    pos = np.asarray(pos, dtype=np.float64) + rng.normal(0.0, noise_pos, size=(2 * n_side**3, 3))
    n = len(pos)
    pair_i, pair_j, rij = [], [], []
    shifts = np.array(
        [[sx, sy, sz] for sx in (-1, 0, 1) for sy in (-1, 0, 1) for sz in (-1, 0, 1)],
        dtype=np.float64,
    )
    shift_vecs = shifts @ cell
    for i in range(n):
        for j in range(n):
            diffs = pos[j][None, :] + shift_vecs - pos[i][None, :]
            dists = np.linalg.norm(diffs, axis=-1)
            for d_idx in np.where((dists > 1e-8) & (dists < rc))[0]:
                pair_i.append(i)
                pair_j.append(j)
                rij.append(diffs[d_idx])
    return (
        cell,
        pos,
        np.asarray(pair_i, dtype=np.int64),
        np.asarray(pair_j, dtype=np.int64),
        np.asarray(rij, dtype=np.float64),
    )


def _isotropic_cubic_frame(rng, noise_e=0.0, noise_f=0.0, noise_mf=0.0, *, with_labels=True):
    cell, pos, pi, pj, rij = _cubic_cell_edges(n_side=2, a=2.86, rc=4.0, rng=rng, noise_pos=0.06)
    n = len(pos)
    species = ["Fe"] * 10 + ["Ni"] * 6
    mags = np.where(np.arange(n) < 10, 2.2, 0.6)
    dirs = rng.normal(size=(n, 3))
    dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
    spins = dirs * mags[:, None]

    # Strictly SO(3) spin-rotation invariant ground truth: soft pair spring + isotropic Heisenberg.
    r0, k_pair, j_ex = 2.86, 0.08, 0.006
    rc_eff = 4.0
    dist = np.linalg.norm(rij, axis=-1)
    fc = 0.5 * (1.0 + np.cos(np.pi * dist / rc_eff))
    d_fc = -0.5 * (np.pi / rc_eff) * np.sin(np.pi * dist / rc_eff)

    e_pair = 0.5 * np.sum(fc * k_pair * (dist - r0) ** 2)
    s_dot = np.sum(spins[pi] * spins[pj], axis=-1)
    e_mag = -0.5 * j_ex * np.sum(fc * s_dot)
    energy = float(e_pair + e_mag - 5.0 * n)

    if not with_labels:
        return {"natoms": n, "cell": cell, "positions": pos, "species": species, "spins": spins}

    u_hat = rij / dist[:, None]
    g_rad = (
        d_fc * k_pair * (dist - r0) ** 2
        + fc * 2.0 * k_pair * (dist - r0)
        - j_ex * d_fc * s_dot
    )[:, None] * u_hat
    forces = np.zeros((n, 3), dtype=np.float64)
    np.add.at(forces, pi, 0.5 * g_rad)
    np.add.at(forces, pj, -0.5 * g_rad)

    mforces = np.zeros((n, 3), dtype=np.float64)
    np.add.at(mforces, pi, j_ex * fc[:, None] * spins[pj])

    if noise_e > 0.0:
        energy += float(rng.normal(0.0, noise_e * n))
    if noise_f > 0.0:
        f_noise = rng.normal(0.0, noise_f, size=forces.shape)
        forces += f_noise - f_noise.mean(axis=0, keepdims=True)
    if noise_mf > 0.0:
        mforces += rng.normal(0.0, noise_mf, size=mforces.shape)

    return {
        "natoms": n,
        "cell": cell,
        "positions": pos,
        "species": species,
        "spins": spins,
        "energy": energy,
        "forces": forces,
        "mforces": mforces,
    }


def _dmi_chiral_frame(spins, *, k_u=2.0e-3, d_0=1.2e-3, j_ex=4.0e-3, strain=0.0):
    """Non-centrosymmetric Fe2Pt3 cell with genuine 2.0 meV/atom uniaxial MAE and DMI."""
    cell = np.diag([9.0, 9.0, 9.0]).astype(np.float64)
    # Fe0, Fe1 along +x; apical Pt0, Pt1 directly along +z above both Fe sites provide an exact
    # uniaxial c-axis crystal field; lateral Pt2 along +y breaks bond inversion for DMI along z.
    pos = np.array(
        [
            [2.0, 4.5, 4.5],
            [4.5 + strain, 4.5, 4.5],
            [2.0, 4.5, 6.6],
            [4.5 + strain, 4.5, 6.6],
            [3.25 + 0.5 * strain, 5.9, 4.5],
        ],
        dtype=np.float64,
    )
    species = ["Fe", "Fe", "Pt", "Pt", "Pt"]
    spins = np.asarray(spins, dtype=np.float64).copy()
    spins[2:] = 0.0
    s0, s1 = spins[0], spins[1]
    n0 = np.linalg.norm(s0)
    n1 = np.linalg.norm(s1)
    # 2 Fe + 3 Pt = 5 atoms, so 2.5 * k_u per active Fe atom gives (E(z)-E(x))/5 = +k_u.
    mae_per_spin_atom = 2.5 * k_u
    e_mae = mae_per_spin_atom * ((s0[2] / n0) ** 2 + (s1[2] / n1) ** 2)
    # Antisymmetric DMI along +z between Fe0 -> Fe1 and isotropic exchange J * S0·S1.
    e_dmi = d_0 * float(np.cross(s0, s1)[2])
    e_ex = -j_ex * float(np.dot(s0, s1))
    e_tot = float(e_mae + e_dmi + e_ex + 0.02 * (strain ** 2) - 4.0)

    def _d_sz2(s):
        norm2 = float(np.dot(s, s))
        return np.array(
            [
                -2.0 * mae_per_spin_atom * s[0] * (s[2] ** 2) / (norm2 ** 2),
                -2.0 * mae_per_spin_atom * s[1] * (s[2] ** 2) / (norm2 ** 2),
                2.0 * mae_per_spin_atom * s[2] * (norm2 - s[2] ** 2) / (norm2 ** 2),
            ],
            dtype=np.float64,
        )

    d_vec = np.array([0.0, 0.0, d_0], dtype=np.float64)
    g_s0 = _d_sz2(s0) + np.cross(s1, d_vec) - j_ex * s1
    g_s1 = _d_sz2(s1) + np.cross(d_vec, s0) - j_ex * s0
    z = np.zeros(3, dtype=np.float64)
    mforces = np.stack([-g_s0, -g_s1, z, z, z], axis=0)
    forces = np.zeros((5, 3), dtype=np.float64)
    forces[0, 0] = 0.04 * strain
    forces[1, 0] = -0.04 * strain
    return {
        "natoms": 5,
        "cell": cell,
        "positions": pos,
        "species": species,
        "spins": spins,
        "energy": e_tot,
        "forces": forces,
        "mforces": mforces,
    }


def _extract_c_fn_arg_names(source: str, fn_name: str):
    match = re.search(rf"{fn_name}\s*\((.*?)\)\s*(?:\{{|;)", source, flags=re.S)
    assert match is not None, f"Could not find {fn_name} in source"
    raw_args = [a.strip() for a in match.group(1).split(",") if a.strip()]
    names = []
    for arg in raw_args:
        names.append(arg.split()[-1].lstrip("*&"))
    return names


@pytest.mark.parametrize(
    "spin_l_max,spin_order,spin_soc,exp_expl,exp_coll,exp_pure_cols,exp_iso_rows",
    [
        (2, 1, 1, 10, 0, 12, 4),
        (2, 2, 1, 20, 3, 18, 4),
        (2, 3, 1, 30, 3, 18, 4),
        (2, 4, 1, 40, 5, 18, 4),
        (4, 4, 1, 164, 10, 33, 7),
        (2, 2, 0, 0, 0, 0, 0),
    ],
)
def test_soc_path_and_sector_masks_across_orders(
    spin_l_max, spin_order, spin_soc, exp_expl, exp_coll, exp_pure_cols, exp_iso_rows
):
    channels = 3
    desc = MagneticPolynomialDescriptor(
        spin_n_max=channels - 1,
        spin_l_max=spin_l_max,
        spin_order=spin_order,
        spin_soc=spin_soc,
        basis_size_radial=6,
        cutoff_radial=4.5,
        num_types=2,
    ).to(torch.float64)

    for buf_name in (
        "soc_explicit_path_mask",
        "soc_collision_path_mask",
        "soc_path_mask",
        "pure_soc_col_mask",
        "iso_norm_col_indices",
    ):
        assert hasattr(desc, buf_name)
        assert buf_name not in desc.state_dict()

    assert int(desc.soc_explicit_path_mask.sum()) == exp_expl
    assert int(desc.soc_collision_path_mask.sum()) == exp_coll
    assert torch.equal(desc.soc_path_mask, desc.soc_explicit_path_mask | desc.soc_collision_path_mask)
    assert int(desc.soc_path_mask.sum()) == exp_expl + exp_coll
    assert int(desc.pure_soc_col_mask.sum()) == exp_pure_cols
    assert tuple(desc.iso_norm_col_indices.shape) == (exp_iso_rows, channels)

    if spin_l_max == 2 and spin_order == 2 and spin_soc == 1:
        rng = np.random.default_rng(101)
        _, pos, pi, pj, rij = _cubic_cell_edges(n_side=2, a=2.86, rc=4.2, rng=rng, noise_pos=0.09)
        n = len(pos)
        types = torch.tensor([0] * 10 + [1] * (n - 10), dtype=torch.long)
        rij_t = torch.tensor(rij, dtype=torch.float64)
        pi_t = torch.tensor(pi, dtype=torch.long)
        pj_t = torch.tensor(pj, dtype=torch.long)
        spins = torch.tensor(rng.normal(size=(n, 3)), dtype=torch.float64)
        rot = torch.tensor(_rotation_matrix([1.0, -2.0, 0.5], 1.15), dtype=torch.float64)
        spins_rot = spins @ rot.T

        # 1) Zeroing only explicit (g>0 & j>0) still leaks strong SO(3) violation via sec[9] (2,+1,+1).
        d_expl_only = MagneticPolynomialDescriptor(
            spin_n_max=2, spin_l_max=2, spin_order=2, spin_soc=1,
            basis_size_radial=6, cutoff_radial=4.5, num_types=2,
        ).to(torch.float64)
        d_expl_only.load_state_dict(desc.state_dict())
        with torch.no_grad():
            d_expl_only.weights[d_expl_only.soc_explicit_path_mask] = 0.0
        q_a = d_expl_only(rij_t, pi_t, pj_t, spins, n, types)
        q_b = d_expl_only(rij_t, pi_t, pj_t, spins_rot, n, types)
        diff_expl = (q_a - q_b).abs()
        assert float(diff_expl.detach().max()) > 0.1
        sec9_col = d_expl_only.sectors[9][3]
        assert float(diff_expl[:, sec9_col:sec9_col + 3].detach().max()) > 0.1
        # All earlier sectors (non-collision) are already invariant when g>0&j>0 is zeroed:
        assert float(diff_expl[:, :sec9_col].detach().max()) < 1e-12

        # 2) Zeroing full soc_path_mask (leaving center_mix untouched!) makes ALL channels SO(3) invariant
        # while retaining genuine isotropic biquadratic (S_i · S_j)^2 non-collinear sensitivity.
        d_full_mask = MagneticPolynomialDescriptor(
            spin_n_max=2, spin_l_max=2, spin_order=2, spin_soc=1,
            basis_size_radial=6, cutoff_radial=4.5, num_types=2,
        ).to(torch.float64)
        d_full_mask.load_state_dict(desc.state_dict())
        with torch.no_grad():
            d_full_mask.weights[d_full_mask.soc_path_mask] = 0.0
        q_c = d_full_mask(rij_t, pi_t, pj_t, spins, n, types)
        q_d = d_full_mask(rij_t, pi_t, pj_t, spins_rot, n, types)
        assert float((q_c - q_d).abs().detach().max()) < 1e-12

        spins_coll = torch.zeros_like(spins)
        spins_coll[:, 2] = spins.norm(dim=-1)
        spins_noncoll = spins_coll.clone()
        spins_noncoll[0::2, 0] = spins_noncoll[0::2, 2]
        spins_noncoll[0::2, 2] = 0.0
        q_coll = d_full_mask(rij_t, pi_t, pj_t, spins_coll, n, types)
        q_noncoll = d_full_mask(rij_t, pi_t, pj_t, spins_noncoll, n, types)
        assert float((q_coll[:, sec9_col:sec9_col + 3] - q_noncoll[:, sec9_col:sec9_col + 3]).abs().detach().max()) > 1e-2

        # 3) apply_soc_init_scale scales ONLY soc_path_mask rows in place and never zeros w0.
        w_before = desc.weights.detach().clone()
        desc.apply_soc_init_scale(0.01)
        torch.testing.assert_close(desc.weights[desc.soc_path_mask], 0.01 * w_before[desc.soc_path_mask])
        torch.testing.assert_close(desc.weights[~desc.soc_path_mask], w_before[~desc.soc_path_mask])


def test_soc_qscaler_cap_prevents_amplification_and_matches_ddp(tmp_path):
    rng = np.random.default_rng(202)
    frames = [_isotropic_cubic_frame(rng, noise_e=1e-3, noise_f=1e-2, noise_mf=1e-2) for _ in range(3)]
    xyz_path = tmp_path / "train.xyz"
    _write_xyz(xyz_path, frames)

    nep_in_text = (
        "model nep_spin\n"
        "version 4\n"
        "type 2 Fe Ni\n"
        "cutoff 4.2 3.8\n"
        "n_max 2 2\n"
        "basis_size 6 6\n"
        "l_max 2 2 1\n"
        "spin_cutoff 4.0\n"
        "spin_n_max 2\n"
        "spin_basis_size 6\n"
        "spin_l_max 2\n"
        "spin_order 2\n"
        "spin_soc 1\n"
        "neuron 8\n"
        "epoch 1\n"
        "batch 2\n"
        "lr 1e-3\n"
        "soc_init_scale 0.01\n"
        "soc_qscaler_cap 1\n"
    )
    cfg_path = tmp_path / "nep.in"
    cfg_path.write_text(nep_in_text)
    cfg = parse_nep_in(str(cfg_path))
    structs = preprocess_structures(frames, cfg, np.float64)
    store = StreamDataStore(structs, torch.device("cpu"), torch.float64, config=cfg)

    torch.manual_seed(7)
    model_uncap = NEPModel(cfg).to(torch.float64)
    # Apply tiny init first deliberately to show uncapped q_scaler would inflate tiny SOC signals back up!
    model_uncap.spin_descriptor.apply_soc_init_scale(0.005)
    stats_uncap = compute_q_scaler(model_uncap, store, backend="loop", batch_size=2, return_rms=True)
    model_uncap.set_q_scaler(*stats_uncap, soc_qscaler_cap=False)

    torch.manual_seed(7)
    model_cap = NEPModel(cfg).to(torch.float64)
    stats_cap = compute_q_scaler(model_cap, store, backend="loop", batch_size=2, return_rms=True)
    model_cap.set_q_scaler(*stats_cap, soc_qscaler_cap=True)
    desc = model_cap.spin_descriptor
    pure_slice = slice(model_cap.struct_dim, None)
    pure_mask = desc.pure_soc_col_mask
    iso_med = model_cap.q_scaler[model_cap.struct_dim + desc.iso_norm_col_indices].median(dim=0).values
    uncap_pure = model_uncap.q_scaler[pure_slice][pure_mask]
    cap_pure = model_cap.q_scaler[pure_slice][pure_mask]
    assert float(uncap_pure.max()) >= 0.99
    assert float(uncap_pure.max() / iso_med.min()) >= 10.0
    assert (cap_pure > 0.0).all()
    assert (cap_pure <= 1.0).all()
    for _, _, _, col, _ in desc.sectors:
        if bool(pure_mask[col]):
            torch.testing.assert_close(
                torch.maximum(model_cap.q_scaler[model_cap.struct_dim + col:model_cap.struct_dim + col + 3], iso_med),
                iso_med,
            )

    # Run single-process vs 2-rank gloo DDP (3 frames -> 1 padding frame on rank 1).
    out_single = tmp_path / "single"
    train_nep(
        str(cfg_path),
        str(xyz_path),
        output_dir=str(out_single),
        device="cpu",
        precision="float64",
        restart=False,
        prediction_interval=1000,
        checkpoint_interval=1,
        run_seed=11,
    )

    out_sharded = tmp_path / "sharded"
    driver = tmp_path / "run_ddp_qscaler.py"
    driver.write_text(
        "import sys\n"
        "from torchnep import train_nep_sharded\n"
        "train_nep_sharded(\n"
        "    sys.argv[1], sys.argv[2], output_dir=sys.argv[3],\n"
        "    precision='float64', use_compile=False, restart=False, prediction_interval=1000,\n"
        "    checkpoint_interval=1000, run_seed=11,\n"
        ")\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(REPO_ROOT) + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else str(REPO_ROOT)
    )
    env["OMP_NUM_THREADS"] = "1"
    env["TORCHNEP_STREAM_THRESHOLD"] = str(2**40)
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        env["TORCH_EXTENSIONS_DIR"] = os.environ["TORCH_EXTENSIONS_DIR"]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--node_rank=0",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={_find_free_port()}",
            str(driver),
            str(cfg_path),
            str(xyz_path),
            str(out_sharded),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout

    calc_single = NEPCalculator(out_single / "nep_final.txt", dtype=torch.float64)
    calc_sharded = NEPCalculator(out_sharded / "nep_final.txt", dtype=torch.float64)
    torch.testing.assert_close(calc_sharded.q_scaler, calc_single.q_scaler, rtol=1e-12, atol=1e-12)
    assert (calc_single.q_scaler > 0.0).all()

    # Verify resume preserves checkpoint q_scaler and does NOT re-scale soc weights.
    ckpt_before = torch.load(out_single / "checkpoint.pt", map_location="cpu", weights_only=False)
    saved_q_scaler = ckpt_before["model_state"]["q_scaler"].clone()
    resume_a = tmp_path / "resume_a"
    resume_b = tmp_path / "resume_b"
    shutil.copytree(out_single, resume_a)
    shutil.copytree(out_single, resume_b)
    cfg_a = tmp_path / "nep_resume_a.in"
    cfg_b = tmp_path / "nep_resume_b.in"
    cfg_a.write_text(
        nep_in_text.replace("epoch 1\n", "epoch 2\n")
        .replace("soc_init_scale 0.01\n", "soc_init_scale 1.0\n")
        .replace("soc_qscaler_cap 1\n", "soc_qscaler_cap 0\n")
    )
    cfg_b.write_text(
        nep_in_text.replace("epoch 1\n", "epoch 2\n")
        .replace("soc_init_scale 0.01\n", "soc_init_scale 0.005\n")
    )
    for r_cfg, r_dir in ((cfg_a, resume_a), (cfg_b, resume_b)):
        train_nep(
            str(r_cfg),
            str(xyz_path),
            output_dir=str(r_dir),
            device="cpu",
            precision="float64",
            restart=True,
            prediction_interval=1000,
            checkpoint_interval=1,
            run_seed=11,
        )
    calc_a = NEPCalculator(resume_a / "nep_final.txt", dtype=torch.float64)
    calc_b = NEPCalculator(resume_b / "nep_final.txt", dtype=torch.float64)
    torch.testing.assert_close(calc_a.q_scaler, saved_q_scaler, rtol=0.0, atol=0.0)
    torch.testing.assert_close(calc_b.q_scaler, saved_q_scaler, rtol=0.0, atol=0.0)
    assert (resume_a / "nep_final.txt").read_text() == (resume_b / "nep_final.txt").read_text()
    ckpt_a = torch.load(resume_a / "checkpoint.pt", map_location="cpu", weights_only=False)
    ckpt_b = torch.load(resume_b / "checkpoint.pt", map_location="cpu", weights_only=False)
    torch.testing.assert_close(
        ckpt_a["model_state"]["spin_descriptor.weights"],
        ckpt_b["model_state"]["spin_descriptor.weights"],
        rtol=0.0,
        atol=0.0,
    )


def test_weight_decay_soc_single_group_and_nan_guard(tmp_path):
    p = tmp_path / "nep.in"
    p.write_text(
        "model nep_spin\nversion 4\ntype 2 Fe Ni\n"
        "cutoff 4.2 3.8\nn_max 2 2\nbasis_size 6 6\nl_max 2 2 1\n"
        "spin_cutoff 4.0\nspin_n_max 2\nspin_basis_size 6\nspin_l_max 2\n"
        "spin_order 2\nspin_soc 1\nneuron 8\n"
    )
    cfg = parse_nep_in(str(p))

    for base_wd, wd_soc in ((0.0, 0.2), (1e-3, 0.2)):
        torch.manual_seed(13)
        model = NEPModel(cfg).to(torch.float64)
        named = [(n, param) for n, param in model.named_parameters() if n != "b1" and param.requires_grad]
        opt = _make_optimizer(named, lr=0.1, weight_decay=base_wd, force_adamw=(wd_soc > 0.0))
        assert isinstance(opt, torch.optim.AdamW)
        assert len(opt.param_groups) == 1

        extra_map = model.soc_extra_weight_decay_map(base_wd, wd_soc)
        desc = model.spin_descriptor
        assert set(extra_map.keys()) == {desc.weights, *(n.w0 for n in model.fitting_nets)}
        assert model.soc_extra_weight_decay_map(base_wd, 0.0) == {}
        if base_wd > 0.0:
            assert model.soc_extra_weight_decay_map(base_wd, 0.5 * base_wd) == {}

        expected_extra = wd_soc - base_wd
        w_extra = extra_map[desc.weights]
        assert torch.all(w_extra[desc.soc_path_mask] == expected_extra)
        assert torch.all(w_extra[~desc.soc_path_mask] == 0.0)
        for net in model.fitting_nets:
            w0_extra = extra_map[net.w0]
            assert torch.all(w0_extra[model.struct_dim:][desc.pure_soc_col_mask] == expected_extra)
            assert torch.all(w0_extra[:model.struct_dim] == 0.0)
            assert torch.all(w0_extra[model.struct_dim:][~desc.pure_soc_col_mask] == 0.0)

        w_init = desc.weights.detach().clone()
        w0_init = model.fitting_nets[0].w0.detach().clone()
        cspin_init = desc.c_spin.detach().clone()
        opt.zero_grad(set_to_none=True)
        for _, param in named:
            param.grad = torch.zeros_like(param)
        entries = list(extra_map.items())
        _apply_extra_decoupled_wd(entries, opt.param_groups[0]["lr"], base_wd)
        opt.step()

        torch.testing.assert_close(
            desc.weights[desc.soc_path_mask],
            w_init[desc.soc_path_mask] * (1.0 - 0.1 * wd_soc),
            rtol=1e-13,
            atol=1e-13,
        )
        torch.testing.assert_close(
            desc.weights[~desc.soc_path_mask],
            w_init[~desc.soc_path_mask] * (1.0 - 0.1 * base_wd),
            rtol=1e-13,
            atol=1e-13,
        )
        torch.testing.assert_close(
            model.fitting_nets[0].w0[model.struct_dim:][desc.pure_soc_col_mask],
            w0_init[model.struct_dim:][desc.pure_soc_col_mask] * (1.0 - 0.1 * wd_soc),
            rtol=1e-13,
            atol=1e-13,
        )
        torch.testing.assert_close(
            model.fitting_nets[0].w0[:model.struct_dim],
            w0_init[:model.struct_dim] * (1.0 - 0.1 * base_wd),
            rtol=1e-13,
            atol=1e-13,
        )
        torch.testing.assert_close(desc.c_spin, cspin_init * (1.0 - 0.1 * base_wd), rtol=1e-13, atol=1e-13)

        # NaN guard: both synchronous skip and async ok_factor=0 leave parameters unchanged.
        w_snap = desc.weights.detach().clone()
        w0_snap = model.fitting_nets[0].w0.detach().clone()
        _apply_extra_decoupled_wd(
            entries, opt.param_groups[0]["lr"], base_wd, ok_factor=torch.tensor(0.0, dtype=torch.float64)
        )
        torch.testing.assert_close(desc.weights, w_snap, rtol=0.0, atol=0.0)
        torch.testing.assert_close(model.fitting_nets[0].w0, w0_snap, rtol=0.0, atol=0.0)

    # Verify CUDA C++/Python/kernel wiring structurally even when running on CPU/macOS.
    cu_src = (REPO_ROOT / "torchnep" / "csrc" / "fused_adam.cu").read_text()
    cpp_src = (REPO_ROOT / "torchnep" / "csrc" / "spin_ops.cpp").read_text()
    py_src = (REPO_ROOT / "torchnep" / "spin_ops.py").read_text()
    cu_args = _extract_c_fn_arg_names(cu_src, "fused_clip_amsgrad_step_cuda")
    cpp_args = _extract_c_fn_arg_names(cpp_src, "fused_clip_amsgrad_step_cuda")
    assert cu_args == cpp_args
    assert "extra_wd_flat" in cu_args
    assert len(cu_args) == 24
    py_tree = ast.parse(py_src)
    step_calls = [
        node
        for node in ast.walk(py_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Attribute)
        and node.func.attr == "fused_clip_amsgrad_step"
    ]
    assert len(step_calls) == 1
    assert len(step_calls[0].args) == 24
    assert any(
        isinstance(arg, ast.Attribute) and arg.attr == "extra_wd_flat"
        for arg in step_calls[0].args
    )
    assert "step_buf[6] = lr;" in cu_src
    assert "step_buf.numel() >= 7" in cu_src
    assert "step_buf[4] < 0.5" in cu_src
    assert "1.0 - step_buf[6] * (weight_decay + extra_wd)" in cu_src


def test_fused_clip_amsgrad_cuda_extra_wd_parity():
    if not torch.cuda.is_available() or spin_ops._extension() is None:
        pytest.skip("CUDA + compiled extension required for FusedClipAMSGrad execution test")
    import copy

    cfg_dict = {
        "model": "nep_spin",
        "num_types": 1,
        "type_names": ["Fe"],
        "cutoff_radial": 4.2,
        "cutoff_angular": 3.8,
        "n_max_radial": 2,
        "n_max_angular": 2,
        "basis_size_radial": 6,
        "basis_size_angular": 6,
        "l_max": [2, 2, 0],
        "neuron": 8,
        "spin_cutoff": [4.0],
        "spin_n_max": 2,
        "spin_basis_size": 6,
        "spin_l_max": 2,
        "spin_order": 2,
        "spin_soc": 1,
        "spin_type": ["Fe"],
    }
    lr, wd, wd_soc = 1e-2, 1e-4, 0.2
    for dtype, rtol, atol in ((torch.float64, 1e-12, 1e-12), (torch.float32, 1e-5, 1e-6)):
        torch.manual_seed(29)
        ref = NEPModel(dict(cfg_dict)).cuda().to(dtype)
        fused_m = copy.deepcopy(ref)
        ref_named = [(n, param) for n, param in ref.named_parameters() if n != "b1" and param.requires_grad]
        fus_named = [(n, param) for n, param in fused_m.named_parameters() if n != "b1" and param.requires_grad]
        opt_ref = _make_optimizer(ref_named, lr, wd, force_adamw=True)
        opt_fus = _make_optimizer(fus_named, lr, wd, force_adamw=True)
        assert len(opt_fus.param_groups) == 1
        extra_ref = list(ref.soc_extra_weight_decay_map(wd, wd_soc).items())
        extra_fus = fused_m.soc_extra_weight_decay_map(wd, wd_soc)
        fused = spin_ops.FusedClipAMSGrad.maybe_create(opt_fus, 5.0, extra_wd_map=extra_fus)
        assert fused is not None
        fused.prepare_epoch()
        n_bad = torch.zeros((), dtype=dtype, device="cuda")
        max_gn = torch.zeros((), dtype=dtype, device="cuda")

        for step_idx in range(3):
            opt_ref.zero_grad(set_to_none=True)
            opt_fus.zero_grad(set_to_none=True)
            for (_, pr), (_, pf) in zip(ref_named, fus_named):
                g = torch.randn_like(pr)
                if step_idx == 2:
                    g.fill_(float("nan"))
                pr.grad = g.clone()
                pf.grad = g.clone()
            gn_r = torch.nn.utils.clip_grad_norm_([pr for _, pr in ref_named], 5.0)
            if torch.isfinite(gn_r):
                _apply_extra_decoupled_wd(extra_ref, lr, wd)
                opt_ref.step()
            fused.step(n_bad, max_gn)
        torch.cuda.synchronize()
        assert float(n_bad.item()) == 1.0
        for (_, pr), (_, pf) in zip(ref_named, fus_named):
            torch.testing.assert_close(pf, pr, rtol=rtol, atol=atol)


def test_suppresses_spurious_soc_on_noisy_isotropic_cubic(tmp_path):
    # A) Exactness of compute_so3_spin_energy_delta with active ZBL + spin_wall + energy_baseline + b1.
    rng = np.random.default_rng(303)
    base_frames = [_isotropic_cubic_frame(rng, noise_e=0.0, noise_f=0.0, noise_mf=0.0) for _ in range(4)]
    nep_zbl_in = tmp_path / "nep_zbl.in"
    nep_zbl_in.write_text(
        "model nep_spin\nversion 4\ntype 2 Fe Ni\nzbl 2.2\n"
        "cutoff 4.2 3.8\nn_max 2 2\nbasis_size 6 6\nl_max 2 2 1\n"
        "spin_cutoff 4.0\nspin_n_max 2\nspin_basis_size 6\nspin_l_max 2\n"
        "spin_order 2\nspin_soc 1\nspin_type Fe\n"
        "spin_wall 0.2 1.0 3.0 1.5  0 0 0 0\nneuron 8\n"
    )
    cfg_zbl = parse_nep_in(str(nep_zbl_in))
    structs_zbl = preprocess_structures(base_frames, cfg_zbl, np.float64)
    store_zbl = StreamDataStore(structs_zbl, torch.device("cpu"), torch.float64, config=cfg_zbl)
    batch = store_zbl.collate([0, 1, 2])
    torch.manual_seed(3)
    m_zbl = NEPModel(cfg_zbl).to(torch.float64)
    m_zbl.set_energy_baseline(torch.tensor([-3.5, -4.1], dtype=torch.float64))
    with torch.no_grad():
        m_zbl.b1.fill_(1.75)

    rots = sample_so3_matrices(3, generator=torch.Generator().manual_seed(99), device="cpu", dtype=torch.float64)
    delta_fast = m_zbl.compute_so3_spin_energy_delta(batch, rots, backend="loop")

    batch_rot = dict(batch)
    batch_rot["spins"] = torch.bmm(rots[batch["struct_idx"]], batch["spins"].unsqueeze(-1)).squeeze(-1)
    out_orig = m_zbl.compute_properties_cached(
        batch, need_forces=False, need_virial=False, backend="loop"
    )
    out_rot = m_zbl.compute_properties_cached(
        batch_rot, need_forces=False, need_virial=False, backend="loop"
    )
    e_orig = torch.zeros(3, dtype=torch.float64).index_add(0, batch["struct_idx"], out_orig["Ei"])
    e_rot = torch.zeros(3, dtype=torch.float64).index_add(0, batch_rot["struct_idx"], out_rot["Ei"])
    delta_exact = (e_rot - e_orig) / batch["natoms"].to(torch.float64)
    torch.testing.assert_close(delta_fast, delta_exact, rtol=1e-12, atol=1e-12)
    # Gradients flow into both descriptor weights and NN weights through the energy difference.
    (delta_fast.square().sum()).backward()
    assert m_zbl.spin_descriptor.weights.grad is not None and float(m_zbl.spin_descriptor.weights.grad.abs().max()) > 0
    assert m_zbl.fitting_nets[0].w0.grad is not None and float(m_zbl.fitting_nets[0].w0.grad.abs().max()) > 0

    # B) 300 K noisy isotropic cubic Fe-Ni training benchmark: Baseline vs Pillar 1, Pillar 2, Pillar 1+2.
    train_frames = [_isotropic_cubic_frame(rng, noise_e=0.0025, noise_f=0.025, noise_mf=0.025) for _ in range(16)]
    test_frames = [_isotropic_cubic_frame(rng, noise_e=0.0, noise_f=0.0, noise_mf=0.0) for _ in range(6)]
    whitelist_frames = [
        _isotropic_cubic_frame(rng, with_labels=False) for _ in range(3)
    ]  # odd count = 3 for DDP test too

    train_xyz = tmp_path / "noisy_cubic.xyz"
    whitelist_xyz = tmp_path / "cubic_whitelist.xyz"
    _write_xyz(train_xyz, train_frames)
    _write_xyz(whitelist_xyz, whitelist_frames)

    common_cfg = (
        "model nep_spin\n"
        "version 4\n"
        "type 2 Fe Ni\n"
        "cutoff 4.2 3.8\n"
        "n_max 2 2\n"
        "basis_size 6 6\n"
        "l_max 2 2 1\n"
        "spin_cutoff 4.0\n"
        "spin_n_max 2\n"
        "spin_basis_size 6\n"
        "spin_l_max 2\n"
        "spin_order 2\n"
        "spin_soc 1\n"
        "neuron 12\n"
        "lambda_e 1.0\n"
        "lambda_f 1.0\n"
        "lambda_v 0.0\n"
        "lambda_m 1.0\n"
        "lambda_tau 0.0\n"
        "weight_decay 1e-4\n"
        "lr 8e-3\n"
        "batch 4\n"
        "epoch 70\n"
    )
    variants = {
        "baseline": "",
        "pillar1": "soc_init_scale 0.005\nsoc_qscaler_cap 1\nweight_decay_soc 0.5\n",
        "pillar2": (
            f"lambda_soc_rotation 1000.0\nsoc_deadzone_mev 0.05\nsoc_rotation_file {whitelist_xyz}\n"
        ),
        "pillar12": (
            "soc_init_scale 0.005\nsoc_qscaler_cap 1\nweight_decay_soc 0.5\n"
            f"lambda_soc_rotation 1000.0\nsoc_deadzone_mev 0.05\nsoc_rotation_file {whitelist_xyz}\n"
        ),
    }

    eval_rots = sample_so3_matrices(8, generator=torch.Generator().manual_seed(77), device="cpu", dtype=torch.float64)
    spans = {}
    metrics = {}
    for name, extra in variants.items():
        cfg_file = tmp_path / f"nep_{name}.in"
        cfg_file.write_text(common_cfg + extra)
        out_dir = tmp_path / f"run_{name}"
        train_nep(
            str(cfg_file),
            str(train_xyz),
            output_dir=str(out_dir),
            device="cpu",
            precision="float64",
            restart=False,
            prediction_interval=1000,
            checkpoint_interval=1000,
            run_seed=42,
        )
        calc = NEPCalculator(out_dir / "nep_final.txt", dtype=torch.float64)
        e_errs, f_errs, mf_errs, rot_deltas = [], [], [], []
        for frame in test_frames:
            n_at = len(frame["species"])
            pred = calc.compute(frame["species"], frame["positions"], frame["cell"], spins=frame["spins"])
            pred_e = float(pred["energy"].sum())
            e_errs.append((pred_e - frame["energy"]) / n_at)
            f_errs.append(pred["forces"].detach().cpu().numpy() - frame["forces"])
            mf_errs.append(pred["mforces"].detach().cpu().numpy() - frame["mforces"])
            es = [pred_e / n_at]
            for r in eval_rots:
                r_pred = calc.compute(
                    frame["species"], frame["positions"], frame["cell"], spins=frame["spins"] @ r.numpy().T
                )
                es.append(float(r_pred["energy"].sum()) / n_at)
            rot_deltas.append(max(es) - min(es))
        spans[name] = float(np.mean(rot_deltas))
        metrics[name] = {
            "e_rmse": float(np.sqrt(np.mean(np.square(e_errs)))),
            "f_rmse": float(np.sqrt(np.mean(np.square(np.concatenate(f_errs))))),
            "mf_rmse": float(np.sqrt(np.mean(np.square(np.concatenate(mf_errs))))),
        }

    assert spans["pillar1"] < 0.5 * spans["baseline"], f"spans={spans}"
    assert spans["pillar2"] < 0.5 * spans["baseline"], f"spans={spans}"
    assert spans["pillar12"] < 0.25 * spans["baseline"], f"spans={spans}"
    assert spans["pillar12"] < 0.3e-3, f"residual fake SOC too large: {spans}"
    assert metrics["pillar12"]["e_rmse"] <= metrics["baseline"]["e_rmse"] * 1.15 + 1e-4
    assert metrics["pillar12"]["f_rmse"] <= metrics["baseline"]["f_rmse"] * 1.15 + 1e-3
    assert metrics["pillar12"]["mf_rmse"] <= metrics["baseline"]["mf_rmse"] * 1.15 + 1e-3

    # C) 2-rank gloo DDP train_nep_sharded smoke with lambda_soc_rotation > 0 and odd whitelist count (3).
    ddp_cfg = tmp_path / "nep_ddp.in"
    ddp_cfg.write_text(
        common_cfg.replace("epoch 70\n", "epoch 2\n")
        + variants["pillar12"]
    )
    ddp_out = tmp_path / "ddp_p12"
    driver = tmp_path / "run_ddp_soc_rot.py"
    driver.write_text(
        "import sys\n"
        "from torchnep import train_nep_sharded\n"
        "train_nep_sharded(\n"
        "    sys.argv[1], sys.argv[2], output_dir=sys.argv[3],\n"
        "    precision='float64', use_compile=False, restart=False, prediction_interval=1000,\n"
        "    checkpoint_interval=1000, run_seed=42,\n"
        ")\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(REPO_ROOT) + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else str(REPO_ROOT)
    )
    env["OMP_NUM_THREADS"] = "1"
    env["TORCHNEP_STREAM_THRESHOLD"] = str(2**40)
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        env["TORCH_EXTENSIONS_DIR"] = os.environ["TORCH_EXTENSIONS_DIR"]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--node_rank=0",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={_find_free_port()}",
            str(driver),
            str(ddp_cfg),
            str(train_xyz),
            str(ddp_out),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout
    assert "SO(3) rotation whitelist: 3 frames" in completed.stdout
    assert (ddp_out / "nep_final.txt").is_file()
    loss_rows = [
        line.split()
        for line in (ddp_out / "loss.out").read_text().splitlines()
        if line.strip() and not line.lstrip().startswith("#")
    ]
    assert len(loss_rows) == 2
    assert all(math.isfinite(float(x)) for row in loss_rows for x in row[1:])


def test_preserves_true_soc_anisotropy_and_dmi(tmp_path):
    rng = np.random.default_rng(404)
    k_u = 2.0e-3  # 2.0 meV/atom MAE target
    d_0 = 1.5e-3  # strong DMI target
    train_frames = []
    mag = 2.0
    z = [0.0, 0.0, 0.0]
    for theta in np.linspace(0.0, math.pi, 9):
        for phi in (0.0, 0.25 * math.pi, 0.5 * math.pi):
            v = [
                mag * math.sin(theta) * math.cos(phi),
                mag * math.sin(theta) * math.sin(phi),
                mag * math.cos(theta),
            ]
            train_frames.append(_dmi_chiral_frame([v, v, z, z, z], k_u=k_u, d_0=d_0, strain=0.0))
    for base_a in (0.0, 0.5 * math.pi):
        for delta in np.linspace(-math.pi, math.pi, 8, endpoint=False):
            s0 = [mag * math.cos(base_a), mag * math.sin(base_a), 0.0]
            s1 = [mag * math.cos(base_a + delta), mag * math.sin(base_a + delta), 0.0]
            train_frames.append(_dmi_chiral_frame([s0, s1, z, z, z], k_u=k_u, d_0=d_0, strain=0.0))
    for _ in range(12):
        dirs = rng.normal(size=(5, 3))
        dirs /= np.linalg.norm(dirs, axis=-1, keepdims=True)
        train_frames.append(_dmi_chiral_frame(mag * dirs, k_u=k_u, d_0=d_0, strain=0.0))

    xyz_path = tmp_path / "dmi_mae.xyz"
    _write_xyz(xyz_path, train_frames)

    cfg_path = tmp_path / "nep_true_soc.in"
    cfg_path.write_text(
        "model nep_spin\n"
        "version 4\n"
        "type 2 Fe Pt\n"
        "cutoff 4.2 3.8\n"
        "n_max 2 2\n"
        "basis_size 6 6\n"
        "l_max 2 0 0\n"
        "spin_cutoff 3.0\n"
        "spin_n_max 2\n"
        "spin_basis_size 6\n"
        "spin_l_max 2\n"
        "spin_order 2\n"
        "spin_soc 1\n"
        "spin_type Fe\n"
        "neuron 20\n"
        "lambda_e 10.0\n"
        "lambda_f 0.0\n"
        "lambda_v 0.0\n"
        "lambda_m 1.0\n"
        "lambda_tau 0.0\n"
        "weight_decay 1e-5\n"
        "soc_init_scale 0.05\n"
        "soc_qscaler_cap 1\n"
        "weight_decay_soc 5e-4\n"
        "lr 8e-3\n"
        "batch 8\n"
        "epoch 240\n"
        "stage2 1\n"
        "start_stage2 120\n"
        "stage2_lr 2e-3\n"
        "stage2_lambda_e 20.0\n"
        "stage2_lambda_f 0.0\n"
        "stage2_lambda_m 1.0\n"
    )
    out_dir = tmp_path / "true_soc"
    train_nep(
        str(cfg_path),
        str(xyz_path),
        output_dir=str(out_dir),
        device="cpu",
        precision="float64",
        restart=False,
        prediction_interval=1000,
        checkpoint_interval=1000,
        run_seed=19,
    )
    calc = NEPCalculator(out_dir / "nep_final.txt", dtype=torch.float64)

    f_x = _dmi_chiral_frame([[mag, 0, 0], [mag, 0, 0], z, z, z], k_u=k_u, d_0=d_0)
    f_y = _dmi_chiral_frame([[0, mag, 0], [0, mag, 0], z, z, z], k_u=k_u, d_0=d_0)
    f_z = _dmi_chiral_frame([[0, 0, mag], [0, 0, mag], z, z, z], k_u=k_u, d_0=d_0)
    f_cw = _dmi_chiral_frame([[mag, 0, 0], [0, mag, 0], z, z, z], k_u=k_u, d_0=d_0)
    f_ccw = _dmi_chiral_frame([[mag, 0, 0], [0, -mag, 0], z, z, z], k_u=k_u, d_0=d_0)

    e_x = float(calc.compute(f_x["species"], f_x["positions"], f_x["cell"], spins=f_x["spins"])["energy"].sum())
    e_y = float(calc.compute(f_y["species"], f_y["positions"], f_y["cell"], spins=f_y["spins"])["energy"].sum())
    e_z = float(calc.compute(f_z["species"], f_z["positions"], f_z["cell"], spins=f_z["spins"])["energy"].sum())
    e_cw = float(calc.compute(f_cw["species"], f_cw["positions"], f_cw["cell"], spins=f_cw["spins"])["energy"].sum())
    e_ccw = float(calc.compute(f_ccw["species"], f_ccw["positions"], f_ccw["cell"], spins=f_ccw["spins"])["energy"].sum())

    true_mae_zx = (f_z["energy"] - f_x["energy"]) / 5.0
    true_mae_zy = (f_z["energy"] - f_y["energy"]) / 5.0
    pred_mae_zx = (e_z - e_x) / 5.0
    pred_mae_zy = (e_z - e_y) / 5.0
    true_dmi = f_cw["energy"] - f_ccw["energy"]
    pred_dmi = e_cw - e_ccw

    assert math.isclose(true_mae_zx, 2.0e-3, rel_tol=1e-9)
    assert math.isclose(true_mae_zy, 2.0e-3, rel_tol=1e-9)
    assert abs(pred_mae_zx - true_mae_zx) / abs(true_mae_zx) < 0.05
    assert abs(pred_mae_zy - true_mae_zy) / abs(true_mae_zy) < 0.05
    assert abs(pred_dmi - true_dmi) / abs(true_dmi) < 0.05


def test_nep_txt_export_c516_byte_compat_and_inference_parity(tmp_path):
    rng = np.random.default_rng(505)
    frames = [_isotropic_cubic_frame(rng, noise_e=1e-3, noise_f=1e-2, noise_mf=1e-2) for _ in range(4)]
    wl_frames = [_isotropic_cubic_frame(rng, with_labels=False) for _ in range(2)]
    train_xyz = tmp_path / "train.xyz"
    wl_xyz = tmp_path / "wl.xyz"
    _write_xyz(train_xyz, frames)
    _write_xyz(wl_xyz, wl_frames)

    cfg_path = tmp_path / "nep.in"
    cfg_path.write_text(
        "model nep_spin\nversion 4\ntype 2 Fe Ni\n"
        "cutoff 4.2 3.8\nn_max 2 2\nbasis_size 6 6\nl_max 2 2 1\n"
        "spin_cutoff 4.0\nspin_n_max 2\nspin_basis_size 6\nspin_l_max 2\n"
        "spin_order 2\nspin_soc 1\nneuron 8\n"
        "weight_decay 1e-4\nweight_decay_soc 0.02\n"
        "soc_init_scale 0.01\nsoc_qscaler_cap 1\n"
        f"lambda_soc_rotation 10.0\nsoc_deadzone_mev 0.2\nsoc_rotation_file {wl_xyz}\n"
        "lr 1e-3\nbatch 2\nepoch 2\n"
    )
    out_dir = tmp_path / "export_run"
    train_nep(
        str(cfg_path),
        str(train_xyz),
        output_dir=str(out_dir),
        device="cpu",
        precision="float64",
        restart=False,
        prediction_interval=1000,
        checkpoint_interval=1000,
        run_seed=31,
    )

    nep_txt = out_dir / "nep_final.txt"
    txt = nep_txt.read_text()
    for key in SOC_TRAIN_KEYS:
        assert key not in txt
    parsed_cfg, blocks, _ = spin_schema.read_nep_model(str(nep_txt))
    q_scaler = blocks["q_scaler"]
    assert parsed_cfg["spin_mode"] == 1 and parsed_cfg["spin_soc"] == 1
    assert np.all(np.isfinite(q_scaler)) and np.all(q_scaler > 0.0)

    # Check exact inference parity between NEPModel and NEPCalculator + tiny 1e-60 FP32 safety.
    cfg = parse_nep_in(str(cfg_path))
    model = NEPModel(cfg).to(torch.float64)
    model.load_weights_from_nep_txt(str(nep_txt))
    with torch.no_grad():
        model.spin_descriptor.weights[model.spin_descriptor.soc_path_mask] = 1e-60
    subnormal_txt = tmp_path / "nep_tiny.txt"
    spin_schema.save_nep_model(model, str(subnormal_txt), 32, 32)

    for check_txt in (nep_txt,):
        calc64 = NEPCalculator(check_txt, dtype=torch.float64)
        model_ref = NEPModel(cfg).to(torch.float64)
        model_ref.load_weights_from_nep_txt(str(check_txt))
        probe = frames[0]
        structs = preprocess_structures([probe], cfg, np.float64)
        batch = StreamDataStore(structs, torch.device("cpu"), torch.float64, config=cfg).collate([0])
        batch["need_mforce"] = True
        batch["need_tau"] = True
        res_m = model_ref.compute_properties_cached(
            batch, need_forces=True, need_virial=True, backend="loop"
        )
        res_c = calc64.compute(
            probe["species"], probe["positions"], probe["cell"], spins=probe["spins"], compute_descriptor=True
        )
        q_spin_ref = model_ref.spin_descriptor(
            batch["rij_spin"], batch["pair_i_spin"], batch["pair_j_spin"],
            batch["spins"], batch["N"], batch["atom_types"], model_ref.spin_dof_type_active,
        ) * model_ref.q_scaler[model_ref.struct_dim:]
        torch.testing.assert_close(q_spin_ref.detach(), res_c["descriptor"][:, model_ref.struct_dim:], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(res_m["Ei"].detach(), res_c["energy"], atol=1e-7, rtol=1e-8)
        torch.testing.assert_close(res_m["forces"].detach(), res_c["forces"], atol=1e-7, rtol=1e-8)
        torch.testing.assert_close(res_m["mforces"].detach(), res_c["mforces"], atol=1e-7, rtol=1e-8)
        torch.testing.assert_close(res_m["tau"].detach(), res_c["tau"], atol=1e-7, rtol=1e-8)
        torch.testing.assert_close(res_m["virial"].sum(dim=0).detach(), res_c["virial"].sum(dim=0), atol=1e-7, rtol=1e-8)

        # With identical pre-existing _c3b.._c4b2 constant tables, NEPModel and NEPCalculator agree to <1e-10.
        for attr in ("_c3b", "_c4b", "_c5b", "_c4b2"):
            setattr(model_ref, attr, getattr(calc64, attr).clone())
        res_m_exact = model_ref.compute_properties_cached(
            batch, need_forces=True, need_virial=True, backend="loop"
        )
        torch.testing.assert_close(res_m_exact["Ei"].detach(), res_c["energy"], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(res_m_exact["Etot"].squeeze(0).detach(), res_c["energy"].sum(), atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(res_m_exact["forces"].detach(), res_c["forces"], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(res_m_exact["mforces"].detach(), res_c["mforces"], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(res_m_exact["tau"].detach(), res_c["tau"], atol=1e-10, rtol=1e-10)
        torch.testing.assert_close(res_m_exact["virial"].sum(dim=0).detach(), res_c["virial"].sum(dim=0), atol=1e-10, rtol=1e-10)

    calc32 = NEPCalculator(subnormal_txt, dtype=torch.float32)
    res32 = calc32.compute(frames[0]["species"], frames[0]["positions"], frames[0]["cell"], spins=frames[0]["spins"])
    assert torch.isfinite(res32["energy"]).all() and torch.isfinite(res32["forces"]).all() and torch.isfinite(res32["mforces"]).all()


def test_soc_config_validation_and_default_backward_compat(tmp_path):
    rng = np.random.default_rng(606)
    frames = [_isotropic_cubic_frame(rng, noise_e=1e-3, noise_f=1e-2, noise_mf=1e-2) for _ in range(4)]
    train_xyz = tmp_path / "train.xyz"
    _write_xyz(train_xyz, frames)
    empty_xyz = tmp_path / "empty.xyz"
    empty_xyz.write_text("")
    zero_spin_xyz = tmp_path / "zero_spin.xyz"
    zf = dict(frames[0])
    zf["spins"] = np.zeros_like(zf["spins"])
    _write_xyz(zero_spin_xyz, [zf])

    # 1) Non-magnetic or spin_soc=0 rejects any SOC regularization option.
    base_nonmag = "model nep\nversion 4\ntype 2 Fe Ni\n"
    for bad_line in (
        "soc_init_scale 0.5\n",
        "soc_qscaler_cap 1\n",
        "weight_decay_soc 1e-2\n",
        f"lambda_soc_rotation 1.0\nsoc_rotation_file {train_xyz}\n",
        "soc_deadzone_mev 0.1\n",
        f"soc_rotation_file {train_xyz}\n",
        "soc_rotation_every 2\n",
    ):
        p = tmp_path / "bad_nonmag.in"
        p.write_text(base_nonmag + bad_line)
        with pytest.raises(ValueError, match="spin_soc 1"):
            parse_nep_in(str(p))

        p2 = tmp_path / "bad_nosoc.in"
        p2.write_text("model nep_spin\nspin_soc 0\nversion 4\ntype 2 Fe Ni\n" + bad_line)
        with pytest.raises(ValueError, match="spin_soc 1"):
            parse_nep_in(str(p2))

    # 2) lambda_soc_rotation > 0 rejects missing/nonexistent/empty/zero-spin soc_rotation_file & bad ranges.
    base_soc = "model nep_spin\nspin_soc 1\nversion 4\ntype 2 Fe Ni\n"
    for bad_line in (
        "lambda_soc_rotation 10.0\n",
        f"lambda_soc_rotation 10.0\nsoc_rotation_file {tmp_path / 'does_not_exist.xyz'}\n",
        "soc_init_scale 0\n",
        "soc_init_scale 1.2\n",
        "soc_qscaler_cap 2\n",
        "weight_decay_soc -0.1\n",
        "lambda_soc_rotation -1.0\n",
        "soc_deadzone_mev -0.1\n",
        "soc_init_scale 0.5\nsoc_init_scale 0.5\n",
        "soc_rotation_every 0\n",
        "soc_rotation_every -1\n",
        "soc_rotation_every -8\n",
        "soc_rotation_every 1.5\n",
        "soc_rotation_every 2.0\n",
        "soc_rotation_every abc\n",
        "soc_rotation_every\n",
        "soc_rotation_every 2 3\n",
        "soc_rotation_every 2\nsoc_rotation_every 2\n",
    ):
        p = tmp_path / "bad_soc.in"
        p.write_text(base_soc + bad_line)
        with pytest.raises(ValueError):
            parse_nep_in(str(p))

    for bad_val in (0, -2, 1.5, 1.0, True, False, None, "0", "-3", "1.5", "1_0", "abc", ""):
        with pytest.raises(ValueError, match="soc_rotation_every"):
            validate_soc_rotation_every(bad_val)
    assert validate_soc_rotation_every(1) == 1
    assert validate_soc_rotation_every(np.int64(4)) == 4
    assert validate_soc_rotation_every("8") == 8

    for bad_file in (empty_xyz, zero_spin_xyz):
        p = tmp_path / "bad_wl.in"
        p.write_text(base_soc + f"lambda_soc_rotation 5.0\nsoc_rotation_file {bad_file}\n")
        cfg = parse_nep_in(str(p))
        with pytest.raises(ValueError):
            load_soc_rotation_dataset(cfg, config_file=str(p))
        with pytest.raises(ValueError, match="soc_rotation_every"):
            load_soc_rotation_dataset(dict(cfg, soc_rotation_every=0), config_file=str(p))

    # 3) Defaults & byte-exact backward compatibility when all 7 keys are default/omitted.
    plain_in = tmp_path / "plain.in"
    plain_in.write_text(
        base_soc + "cutoff 4.2 3.8\nn_max 2 2\nbasis_size 6 6\nl_max 2 2 1\n"
        "spin_cutoff 4.0\nspin_n_max 2\nspin_basis_size 6\nspin_l_max 2\nspin_order 2\n"
        "neuron 8\nlr 1e-3\nbatch 2\nepoch 2\n"
    )
    explicit_default_in = tmp_path / "explicit_default.in"
    explicit_default_in.write_text(
        plain_in.read_text()
        + "soc_init_scale 1.0\nsoc_qscaler_cap 0\nweight_decay_soc 0.0\n"
        "lambda_soc_rotation 0.0\nsoc_deadzone_mev 0.2\nsoc_rotation_every 1\n"
    )
    every8_in = tmp_path / "every8.in"
    every8_in.write_text(plain_in.read_text() + "soc_rotation_every 8\n")
    cfg_plain = parse_nep_in(str(plain_in))
    assert cfg_plain["soc_init_scale"] == 1.0
    assert cfg_plain["soc_qscaler_cap"] is False
    assert cfg_plain["weight_decay_soc"] == 0.0
    assert cfg_plain["lambda_soc_rotation"] == 0.0
    assert cfg_plain["soc_deadzone_mev"] == 0.2
    assert cfg_plain["soc_rotation_file"] == ""
    assert cfg_plain["soc_rotation_every"] == 1
    assert parse_nep_in(str(every8_in))["soc_rotation_every"] == 8

    out_a = tmp_path / "compat_a"
    out_b = tmp_path / "compat_b"
    train_nep(str(plain_in), str(train_xyz), output_dir=str(out_a), device="cpu", precision="float64",
              restart=False, prediction_interval=1000, checkpoint_interval=1000, run_seed=17)
    train_nep(str(explicit_default_in), str(train_xyz), output_dir=str(out_b), device="cpu", precision="float64",
              restart=False, prediction_interval=1000, checkpoint_interval=1000, run_seed=17)
    assert (out_a / "loss.out").read_text() == (out_b / "loss.out").read_text()
    assert (out_a / "nep_final.txt").read_text() == (out_b / "nep_final.txt").read_text()

    # 4) response_refine remains compatible with new SOC training keys in nep.in.
    ref_base = _dmi_chiral_frame([[2.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    resp_frames = []
    for coord in (-0.1, 0.0, 0.1):
        rf = _dmi_chiral_frame(
            [[2.0, 0.0, 0.0], [2.0 * math.cos(coord), 2.0 * math.sin(coord), 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        )
        rf["response_group"] = "g0"
        rf["response_probe"] = "rotation"
        rf["response_coordinate"] = f"{coord:.6f}"
        resp_frames.append(rf)
    ref_xyz = tmp_path / "ref_train.xyz"
    resp_xyz = tmp_path / "response.xyz"
    _write_xyz(ref_xyz, [ref_base, _dmi_chiral_frame([[0.0, 0.0, 2.0], [0.0, 0.0, 2.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]])])
    _write_xyz(resp_xyz, resp_frames)
    ref_in = tmp_path / "ref.in"
    ref_in.write_text(
        "model nep_spin\nversion 4\ntype 2 Fe Pt\n"
        "cutoff 4.2 3.8\nn_max 2 2\nbasis_size 6 6\nl_max 2 2 1\n"
        "spin_cutoff 3.8\nspin_n_max 2\nspin_basis_size 6\nspin_l_max 2\n"
        "spin_order 2\nspin_soc 1\nspin_type Fe\nneuron 8\n"
        "soc_init_scale 0.5\nsoc_qscaler_cap 1\nweight_decay_soc 1e-4\n"
        f"lambda_soc_rotation 0.5\nsoc_rotation_file {ref_xyz}\n"
        "lambda_spin_response 0.1\nstage2 1\nstart_stage2 1\nepoch 1\nbatch 2\n"
    )
    seed_dir = tmp_path / "ref_seed"
    train_nep(str(ref_in), str(ref_xyz), output_dir=str(seed_dir), device="cpu", precision="float64",
              restart=False, prediction_interval=1000, checkpoint_interval=1000, run_seed=5,
              response_file=str(resp_xyz))
    refine_in = tmp_path / "refine.in"
    refine_in.write_text(ref_in.read_text() + "response_refine 1\n")
    refine_response(
        str(refine_in),
        str(ref_xyz),
        str(seed_dir / "nep_final.txt"),
        output_dir=str(tmp_path / "refined"),
        device="cpu",
        response_file=str(resp_xyz),
    )
    assert (tmp_path / "refined").is_dir()


@pytest.mark.parametrize(
    "device_name,dtype,rtol,atol",
    [
        ("cpu", torch.float64, 1e-12, 1e-12),
        ("cpu", torch.float32, 1e-5, 1e-5),
        ("cuda", torch.float64, 1e-12, 1e-12),
        ("cuda", torch.float32, 1e-5, 1e-5),
    ],
)
def test_soc_rotation_flat_grad_injection_parity(tmp_path, device_name, dtype, rtol, atol):
    if device_name == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required for GPU flat_grad rotation gradient injection test")

    dev = torch.device(device_name)
    np_dtype = np.float64 if dtype == torch.float64 else np.float32
    rng = np.random.default_rng(707)
    main_frames = [_isotropic_cubic_frame(rng, noise_e=1e-3, noise_f=1e-2, noise_mf=1e-2) for _ in range(2)]
    wl_frames = [_isotropic_cubic_frame(rng, with_labels=False) for _ in range(2)]

    # Single-species Fe-only frame leaves Ni fitting-net parameters unused (tests allow_unused=True).
    fe_only = dict(wl_frames[0])
    fe_only["species"] = ["Fe"] * len(fe_only["species"])
    fe_only["spins"] = fe_only["spins"].copy()

    cfg_path = tmp_path / "nep_grad.in"
    cfg_path.write_text(
        "model nep_spin\nversion 4\ntype 2 Fe Ni\n"
        "cutoff 4.2 3.8\nn_max 2 2\nbasis_size 6 6\nl_max 2 2 1\n"
        "spin_cutoff 4.0\nspin_n_max 2\nspin_basis_size 6\nspin_l_max 2\n"
        "spin_order 2\nspin_soc 1\nneuron 8\n"
    )
    cfg = parse_nep_in(str(cfg_path))
    main_store = StreamDataStore(preprocess_structures(main_frames, cfg, np_dtype), dev, dtype, config=cfg)
    wl_store = StreamDataStore(preprocess_structures(wl_frames, cfg, np_dtype), dev, dtype, config=cfg)
    fe_store = StreamDataStore(preprocess_structures([fe_only], cfg, np_dtype), dev, dtype, config=cfg)

    torch.manual_seed(77)
    model_ref = NEPModel(cfg).to(device=dev, dtype=dtype)
    q_stats = compute_q_scaler(model_ref, main_store, backend="loop", batch_size=2, return_rms=True)
    model_ref.set_q_scaler(*q_stats, soc_qscaler_cap=True)
    main_store.set_energy_reference(model_ref.energy_baseline)
    model_ref.train()
    model_inj = copy.deepcopy(model_ref)
    model_inj.train()

    main_batch = main_store.collate([0, 1])
    main_batch["need_mforce"] = True
    main_batch["need_tau"] = False
    global_counts = torch.tensor([2, 32, 2, 32, 0], dtype=dtype, device=dev)
    world_size = 2
    soc_rot_weight = 1.5
    rot_global_count = torch.tensor(2.0, dtype=dtype, device=dev)
    backend = "mulsum" if (device_name == "cuda" and spin_ops.available()) else "loop"

    def _losses(m, rot_s, rot_idx, real_flags):
        m_batch = dict(main_batch)
        res = m.compute_properties_cached(
            m_batch, need_forces=True, need_virial=False, backend=backend, include_baseline=False
        )
        main_loss, _ = _batch_objective(
            m_batch,
            res,
            m.spin_mode,
            m.spin_dof_type_active,
            (1.0, 1.0, 0.0, 1.0, 0.0),
            True,
            False,
            True,
            False,
            global_counts,
            world_size,
        )
        rot_gen = torch.Generator().manual_seed(1234)
        rot_hinge = _soc_rotation_hinge_loss(
            m,
            rot_s,
            rot_idx,
            deadzone_ev=0.0,
            generator=rot_gen,
            backend=backend,
            real_flags=real_flags,
        )
        rot_loss = world_size * soc_rot_weight * rot_hinge / rot_global_count
        return main_loss, rot_loss

    ref_params = [p for n, p in model_ref.named_parameters() if n != "b1" and p.requires_grad]
    inj_params = [p for n, p in model_inj.named_parameters() if n != "b1" and p.requires_grad]
    fused_opt = None
    if device_name == "cuda" and spin_ops._extension() is not None:
        opt_inj = _make_optimizer([(f"p{i}", p) for i, p in enumerate(inj_params)], lr=1e-3, weight_decay=0.0)
        fused_opt = spin_ops.FusedClipAMSGrad.maybe_create(opt_inj, max_grad_norm=10.0)
        assert fused_opt is not None

    max_diff_limit = 1e-12 if dtype == torch.float64 else 1e-5
    for case_name, rot_s, rot_idx, r_flags, expect_nonzero in (
        ("active_all", wl_store, [0, 1], [True, True], True),
        ("padding_only", wl_store, [0, 1], [False, False], False),
        ("partial_species_unused", fe_store, [0], [True], True),
    ):
        for p in ref_params:
            p.grad = None
        m_ref, r_ref = _losses(model_ref, rot_s, rot_idx, r_flags)
        (m_ref + r_ref).backward()

        m_inj, r_inj = _losses(model_inj, rot_s, rot_idx, r_flags)
        if fused_opt is not None:
            fused_opt.ensure_grads_allocated()
            grad_ptrs_before = [p.grad.data_ptr() for p in inj_params]
            fused_opt.zero_grads()
            m_inj.backward()
            main_grad_snap = [p.grad.detach().clone() for p in inj_params]
            fused_opt.pack_grads()
            flat_grad = fused_opt.flat_grad
            flat_ptr_before = flat_grad.data_ptr()
            packed_main_snap = flat_grad.detach().clone()
            fused_opt.add_loss_grads_to_flat(r_inj)
            slices = fused_opt.param_slices
        else:
            for p in inj_params:
                if p.grad is None:
                    p.grad = torch.zeros_like(p)
                else:
                    p.grad.zero_()
            grad_ptrs_before = [p.grad.data_ptr() for p in inj_params]
            m_inj.backward()
            main_grad_snap = [p.grad.detach().clone() for p in inj_params]
            slices = []
            off = 0
            for p in inj_params:
                slices.append((off, off + p.numel()))
                off += p.numel()
            flat_grad = torch.cat([p.grad.reshape(-1) for p in inj_params]).contiguous()
            flat_ptr_before = flat_grad.data_ptr()
            packed_main_snap = flat_grad.detach().clone()
            spin_ops.accumulate_autograd_into_flat_grad(r_inj, inj_params, flat_grad, param_slices=slices)

        assert flat_grad.data_ptr() == flat_ptr_before
        delta_norm = float((flat_grad - packed_main_snap).abs().max())
        if expect_nonzero:
            assert delta_norm > 1e-6, f"{case_name} produced unexpectedly tiny rot delta: {delta_norm}"
        else:
            assert delta_norm == 0.0, f"{case_name} expected zero rot delta, got {delta_norm}"

        for p_ref, p_inj, ptr_before, g_snap, (start, end) in zip(
            ref_params, inj_params, grad_ptrs_before, main_grad_snap, slices
        ):
            assert p_inj.grad is not None and p_inj.grad.data_ptr() == ptr_before
            assert torch.equal(p_inj.grad, g_snap)
            g_inj = flat_grad[start:end].view_as(p_inj)
            assert p_ref.grad is not None
            torch.testing.assert_close(g_inj, p_ref.grad, rtol=rtol, atol=atol)
            assert float((g_inj - p_ref.grad).abs().max()) < max_diff_limit


def test_soc_rotation_every_single_and_ddp_regression(tmp_path, monkeypatch):
    rng = np.random.default_rng(808)
    train_frames = [_isotropic_cubic_frame(rng, noise_e=1e-3, noise_f=1e-2, noise_mf=1e-2) for _ in range(16)]
    wl_frames = [_isotropic_cubic_frame(rng, with_labels=False) for _ in range(3)]
    train8_xyz = tmp_path / "train8.xyz"
    train16_xyz = tmp_path / "train16.xyz"
    wl_xyz = tmp_path / "wl.xyz"
    _write_xyz(train8_xyz, train_frames[:8])
    _write_xyz(train16_xyz, train_frames)
    _write_xyz(wl_xyz, wl_frames)

    base_cfg = (
        "model nep_spin\nversion 4\ntype 2 Fe Ni\n"
        "cutoff 4.2 3.8\nn_max 2 2\nbasis_size 6 6\nl_max 2 2 1\n"
        "spin_cutoff 4.0\nspin_n_max 2\nspin_basis_size 6\nspin_l_max 2\n"
        "spin_order 2\nspin_soc 1\nneuron 8\n"
        "lambda_e 1.0\nlambda_f 1.0\nlambda_v 0.0\nlambda_m 1.0\nlambda_tau 0.0\n"
        "soc_init_scale 0.05\nsoc_qscaler_cap 1\nweight_decay_soc 0.05\n"
        f"lambda_soc_rotation 10.0\nsoc_deadzone_mev 0.05\nsoc_rotation_file {wl_xyz}\n"
        "lr 1e-3\nbatch 2\nepoch 2\n"
    )

    # 1) Single-device train_nep with soc_rotation_every = 1 (vs omitted), 2, and 10 (> steps/epoch=4).
    import torchnep.train as train_mod

    recorded = []
    orig_hinge = train_mod._soc_rotation_hinge_loss

    def _spy_hinge(raw_model, rot_store, indices, **kwargs):
        recorded.append(list(indices))
        return orig_hinge(raw_model, rot_store, indices, **kwargs)

    monkeypatch.setattr(train_mod, "_soc_rotation_hinge_loss", _spy_hinge)

    outputs = {}
    for tag, extra in (("omit", ""), ("every1", "soc_rotation_every 1\n"), ("every2", "soc_rotation_every 2\n"), ("every10", "soc_rotation_every 10\n")):
        recorded.clear()
        cfg_file = tmp_path / f"single_{tag}.in"
        cfg_file.write_text(base_cfg + extra)
        out_dir = tmp_path / f"single_{tag}"
        train_nep(
            str(cfg_file),
            str(train8_xyz),
            output_dir=str(out_dir),
            device="cpu",
            precision="float64",
            restart=False,
            prediction_interval=1000,
            checkpoint_interval=1000,
            run_seed=23,
        )
        outputs[tag] = (out_dir, list(recorded))
        txt = (out_dir / "nep_final.txt").read_text()
        for key in SOC_TRAIN_KEYS:
            assert key not in txt
        loss_rows = [
            line.split()
            for line in (out_dir / "loss.out").read_text().splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
        assert len(loss_rows) == 2
        assert all(math.isfinite(float(x)) for row in loss_rows for x in row[1:])

    assert len(outputs["omit"][1]) == 8
    assert outputs["every1"][1] == outputs["omit"][1]
    assert (outputs["every1"][0] / "loss.out").read_text() == (outputs["omit"][0] / "loss.out").read_text()
    assert (outputs["every1"][0] / "nep_final.txt").read_text() == (outputs["omit"][0] / "nep_final.txt").read_text()

    calls_k2 = outputs["every2"][1]
    assert len(calls_k2) == 4  # 2 epochs * ceil(4 / 2)
    for ep in range(2):
        ep_calls = calls_k2[ep * 2 : (ep + 1) * 2]
        assert sorted(len(c) for c in ep_calls) == [1, 2]
        assert sorted(i for c in ep_calls for i in c) == [0, 1, 2]

    calls_k10 = outputs["every10"][1]
    assert len(calls_k10) == 2  # 2 epochs * ceil(4 / 10)
    for c in calls_k10:
        assert sorted(c) == [0, 1, 2]

    # 2) Structural check: train_sharded no longer blocks capture_updates with `soc_rot_store is None`.
    sharded_src = (REPO_ROOT / "torchnep" / "train_sharded.py").read_text()
    assert "and soc_rot_store is None" not in sharded_src

    # 3) 2-rank gloo DDP train_nep_sharded with soc_rotation_every 2 (8/rank -> 4 steps/epoch, 2/rank wl).
    ddp_cfg = tmp_path / "ddp_every2.in"
    ddp_cfg.write_text(base_cfg + "soc_rotation_every 2\n")
    ddp_out = tmp_path / "ddp_every2"
    driver = tmp_path / "run_ddp_every2.py"
    driver.write_text(
        "import json, os, sys\n"
        "import torch.distributed as dist\n"
        "import torchnep.train_sharded as ts\n"
        "calls = []\n"
        "orig = ts._soc_rotation_hinge_loss\n"
        "def spy(raw_model, rot_store, indices, **kwargs):\n"
        "    calls.append(list(indices))\n"
        "    return orig(raw_model, rot_store, indices, **kwargs)\n"
        "ts._soc_rotation_hinge_loss = spy\n"
        "ts.train_nep_sharded(\n"
        "    sys.argv[1], sys.argv[2], output_dir=sys.argv[3],\n"
        "    precision='float64', use_compile=False, restart=False, prediction_interval=1000,\n"
        "    checkpoint_interval=1000, run_seed=23,\n"
        ")\n"
        "rank = dist.get_rank()\n"
        "with open(os.path.join(sys.argv[3], f'rot_calls_rank{rank}.json'), 'w') as fh:\n"
        "    json.dump(calls, fh)\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(REPO_ROOT) + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else str(REPO_ROOT)
    )
    env["OMP_NUM_THREADS"] = "1"
    env["TORCHNEP_STREAM_THRESHOLD"] = str(2**40)
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        env["TORCH_EXTENSIONS_DIR"] = os.environ["TORCH_EXTENSIONS_DIR"]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--node_rank=0",
            "--nproc_per_node=2",
            "--master_addr=127.0.0.1",
            f"--master_port={_find_free_port()}",
            str(driver),
            str(ddp_cfg),
            str(train16_xyz),
            str(ddp_out),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=120,
    )
    assert completed.returncode == 0, completed.stdout
    assert "SO(3) rotation whitelist: 3 frames (2/rank, lambda=10, deadzone=0.05 meV/atom, every=2)" in completed.stdout
    assert not any(key in (ddp_out / "nep_final.txt").read_text() for key in SOC_TRAIN_KEYS)
    for r in range(2):
        rc = json.loads((ddp_out / f"rot_calls_rank{r}.json").read_text())
        assert len(rc) == 4  # 2 epochs * ceil(4 / 2)
        for ep in range(2):
            assert sorted(i for c in rc[ep * 2 : (ep + 1) * 2] for i in c) == [0, 1]


@pytest.mark.skipif(
    not torch.cuda.is_available() or spin_ops._extension() is None,
    reason="CUDA + compiled extension required for 2-stage DDP CUDA graph test",
)
def test_ddp_cuda_graph_with_soc_rotation_every(tmp_path):
    nproc = 2 if torch.cuda.device_count() >= 2 else 1
    rng = np.random.default_rng(909)
    train_frames = [_isotropic_cubic_frame(rng, noise_e=1e-3, noise_f=1e-2, noise_mf=1e-2) for _ in range(64 * nproc)]
    wl_frames = [_isotropic_cubic_frame(rng, with_labels=False) for _ in range(5)]
    train_xyz = tmp_path / "train_graph.xyz"
    wl_xyz = tmp_path / "wl_graph.xyz"
    _write_xyz(train_xyz, train_frames)
    _write_xyz(wl_xyz, wl_frames)

    cfg_path = tmp_path / "nep_graph.in"
    cfg_path.write_text(
        "model nep_spin\nversion 4\ntype 2 Fe Ni\n"
        "cutoff 4.2 3.8\nn_max 2 2\nbasis_size 6 6\nl_max 2 2 1\n"
        "spin_cutoff 4.0\nspin_n_max 2\nspin_basis_size 6\nspin_l_max 2\n"
        "spin_order 2\nspin_soc 1\nneuron 8\n"
        "lambda_e 1.0\nlambda_f 1.0\nlambda_v 0.0\nlambda_m 1.0\nlambda_tau 0.0\n"
        "soc_init_scale 0.05\nsoc_qscaler_cap 1\nweight_decay_soc 0.05\n"
        f"lambda_soc_rotation 10.0\nsoc_deadzone_mev 0.05\nsoc_rotation_file {wl_xyz}\n"
        "soc_rotation_every 2\n"
        "lr 1e-3\nbatch 2\nepoch 2\n"
    )

    out_graph = tmp_path / "out_graph"
    out_eager = tmp_path / "out_eager"
    driver = tmp_path / "run_ddp_graph.py"
    driver.write_text(
        "import json, os, sys\n"
        "import torch\n"
        "import torch.distributed as dist\n"
        "import torchnep.train_sharded as ts\n"
        "from torchnep.cuda_step_graph import SpinStepGraph\n"
        "stats = {'run_ddp': 0, 'replayed': 0, 'capturing_in_allreduce': 0, 'rot_calls': 0, 'capturing_in_rot': 0}\n"
        "orig_run_ddp = SpinStepGraph.run_ddp\n"
        "def wrapped_run_ddp(self, payload, global_counts_row, fwd_bwd_step, allreduce_fn, opt_step, *, from_gpu_indices=False):\n"
        "    stats['run_ddp'] += 1\n"
        "    def wrapped_allreduce():\n"
        "        if torch.cuda.is_current_stream_capturing():\n"
        "            stats['capturing_in_allreduce'] += 1\n"
        "        return allreduce_fn()\n"
        "    out = orig_run_ddp(self, payload, global_counts_row, fwd_bwd_step, wrapped_allreduce, opt_step, from_gpu_indices=from_gpu_indices)\n"
        "    stats['replayed'] = max(stats['replayed'], self.replayed)\n"
        "    return out\n"
        "SpinStepGraph.run_ddp = wrapped_run_ddp\n"
        "orig_hinge = ts._soc_rotation_hinge_loss\n"
        "def wrapped_hinge(raw_model, rot_store, indices, **kwargs):\n"
        "    stats['rot_calls'] += 1\n"
        "    if torch.cuda.is_current_stream_capturing():\n"
        "        stats['capturing_in_rot'] += 1\n"
        "    return orig_hinge(raw_model, rot_store, indices, **kwargs)\n"
        "ts._soc_rotation_hinge_loss = wrapped_hinge\n"
        "ts.train_nep_sharded(\n"
        "    sys.argv[1], sys.argv[2], output_dir=sys.argv[3],\n"
        "    precision='float64', use_compile=True, restart=False, prediction_interval=1000,\n"
        "    checkpoint_interval=1000, run_seed=19,\n"
        ")\n"
        "rank = dist.get_rank()\n"
        "with open(os.path.join(sys.argv[3], f'graph_stats_rank{rank}.json'), 'w') as fh:\n"
        "    json.dump(stats, fh)\n"
        "SpinStepGraph.for_epoch = classmethod(lambda cls, *a, **kw: None)\n"
        "ts.train_nep_sharded(\n"
        "    sys.argv[1], sys.argv[2], output_dir=sys.argv[4],\n"
        "    precision='float64', use_compile=True, restart=False, prediction_interval=1000,\n"
        "    checkpoint_interval=1000, run_seed=19,\n"
        ")\n"
    )
    env = os.environ.copy()
    env["PYTHONPATH"] = (
        str(REPO_ROOT) + os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else str(REPO_ROOT)
    )
    env["OMP_NUM_THREADS"] = "1"
    env["TORCHNEP_STREAM_THRESHOLD"] = str(2**40)
    if os.environ.get("TORCH_EXTENSIONS_DIR"):
        env["TORCH_EXTENSIONS_DIR"] = os.environ["TORCH_EXTENSIONS_DIR"]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "torch.distributed.run",
            "--nnodes=1",
            "--node_rank=0",
            f"--nproc_per_node={nproc}",
            "--master_addr=127.0.0.1",
            f"--master_port={_find_free_port()}",
            str(driver),
            str(cfg_path),
            str(train_xyz),
            str(out_graph),
            str(out_eager),
        ],
        cwd=tmp_path,
        env=env,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        timeout=300,
    )
    assert completed.returncode == 0, completed.stdout

    for r in range(nproc):
        gs = json.loads((out_graph / f"graph_stats_rank{r}.json").read_text())
        assert gs["run_ddp"] == 64  # 2 epochs * 32 steps
        assert gs["replayed"] >= 60
        assert gs["capturing_in_allreduce"] == 0
        assert gs["capturing_in_rot"] == 0
        assert gs["rot_calls"] == 32  # 2 epochs * ceil(32 / 2)

    txt_graph = (out_graph / "nep_final.txt").read_text()
    for key in SOC_TRAIN_KEYS:
        assert key not in txt_graph
    _, blocks_g, _ = spin_schema.read_nep_model(str(out_graph / "nep_final.txt"))
    _, blocks_e, _ = spin_schema.read_nep_model(str(out_eager / "nep_final.txt"))
    for k in blocks_g:
        np.testing.assert_allclose(blocks_g[k], blocks_e[k], rtol=1e-5, atol=1e-6)
    loss_g = np.loadtxt(out_graph / "loss.out")
    loss_e = np.loadtxt(out_eager / "loss.out")
    np.testing.assert_allclose(loss_g, loss_e, rtol=1e-5, atol=1e-6)
