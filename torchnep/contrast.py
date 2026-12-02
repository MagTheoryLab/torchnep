"""Signed contrasts of magnetic states and phases, weighted per group."""

from collections import Counter, defaultdict

import numpy as np
import torch


def select_contrasts(frames, active_species=None):
    groups = defaultdict(list)
    for f in frames:
        if f.get("response_probe") == "contrast":
            if not f.get("response_group"):
                raise ValueError("contrast requires response_group")
            groups[f["response_group"]].append(f)
    profiles = defaultdict(list)
    for name, members in groups.items():
        frame = members[0]
        profile = frame.get("response_profile")
        keys = ("response_profile", "response_profile_kind", "response_gain_tolerance")
        if any(any(f.get(k) != frame.get(k) for k in keys) for f in members):
            raise ValueError(f"{name}: inconsistent response profile")
        if profile is not None:
            profiles[profile].append(name)
        elif any(k in frame for k in keys[1:]):
            raise ValueError(f"{name}: profile options require response_profile")
    metadata = {}
    for profile, names in profiles.items():
        frames0 = [groups[name][0] for name in names]
        first = frames0[0]
        kind = first.get("response_profile_kind", "vector")
        tolerance = float(first.get("response_gain_tolerance", 0))
        if kind not in ("curve", "vector", "calibrated", "huber") or not 0 <= tolerance < 1:
            raise ValueError(f"{profile}: invalid kind or gain tolerance")
        if kind == "huber" and tolerance:
            raise ValueError(f"{profile}: huber requires zero gain tolerance")
        if kind == "curve" and len(names) < 2:
            raise ValueError(
                f"{profile}: centered curves require multiple observations"
            )
        for f in frames0:
            if (
                f.get("response_profile_kind", "vector") != kind
                or float(f.get("response_gain_tolerance", 0)) != tolerance
                or f.get("response_scale") != first.get("response_scale")
                or f.get("response_observable") != first.get("response_observable")
            ):
                raise ValueError(
                    f"{profile}: incompatible kind, tolerance, observable or scale"
                )
        metadata[profile] = (profile, kind, tolerance, len(names))
    selected = []
    for group, members in sorted(groups.items()):
        first = members[0]
        kind = first.get("response_observable")
        phase_energy = kind == "phase_energy"
        if phase_energy:
            kind = "energy"
        label = {
            "energy": "energy",
            "force": "forces",
            "mforce": "mforces",
            "mforce_site": "mforces",
            "pressure": "virial",
            "torque_slope": "mforces",
        }.get(kind)
        if label is None:
            raise ValueError(
                f"{group}: expected energy, phase_energy, force, mforce, "
                "mforce_site, pressure or torque_slope observable"
            )
        scale = float(first.get("response_scale", np.nan))
        weights = np.array(
            [float(f.get("response_coefficient", np.nan)) for f in members]
        )
        if kind == "torque_slope":
            coords = np.array([f.get("response_coordinate", np.nan) for f in members])
            if (len(coords) != 2 or not np.isfinite(coords).all() or coords[0] == 0
                    or not np.isclose(coords[0], -coords[1], rtol=1e-10, atol=0)):
                raise ValueError(f"{group}: torque_slope requires paired coordinates -h and +h")
            expected = 1 / (2 * coords)
            if any("response_coefficient" in f and not np.isclose(w, e, rtol=1e-10, atol=0)
                   for f, w, e in zip(members, weights, expected)):
                raise ValueError(f"{group}: coefficient disagrees with signed displacement")
            weights = expected
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(f"{group}: response_scale must be positive and finite")
        single_mforce = kind in ("mforce", "mforce_site") and len(members) == 1
        if single_mforce:
            if not np.isfinite(weights).all() or np.any(weights == 0):
                raise ValueError(f"{group}: require nonzero finite coefficient")
        elif (
            len(members) < 2
            or not np.isfinite(weights).all()
            or np.any(weights == 0)
            or abs(weights.sum()) > 1e-12 * abs(weights).sum()
        ):
            raise ValueError(
                f"{group}: require nonzero signed coefficients summing to zero"
            )
        if phase_energy and (len(members) != 2 or
                             Counter(members[1]["species"]) != Counter(first["species"])):
            raise ValueError(f"{group}: phase_energy requires two frames with identical species counts")
        mode = first.get("response_mode")
        tensor = first.get("response_tensor")
        if (mode is not None and kind not in ("force", "mforce", "mforce_site")) or (
            tensor is not None and kind != "pressure"
        ):
            raise ValueError(f"{group}: projection and observable do not match")
        if kind == "mforce_site" and mode is None:
            raise ValueError(f"{group}: mforce_site requires response_mode")
        basis = first.get("response_exclude_basis")
        if basis is not None and (kind not in ("force", "mforce") or mode is not None):
            raise ValueError(f"{group}: excluded modes require unprojected forces or mforces")
        proj = mode if mode is not None else tensor
        if proj is not None:
            proj = np.asarray(proj, dtype=np.float64)
            shape = (first["natoms"], 3) if kind in ("force", "mforce", "mforce_site") else (3, 3)
            if proj.shape != shape or not np.isfinite(proj).all() or not np.any(proj):
                raise ValueError(f"{group}: invalid projection")
            if kind == "pressure" and not np.allclose(proj, proj.T, rtol=0, atol=1e-12):
                raise ValueError(f"{group}: pressure projection must be symmetric")
        if basis is not None:
            rows = np.asarray(basis, dtype=np.float64)
            if (rows.ndim != 2 or rows.shape[0] == 0 or rows.shape[1] != 3 * first["natoms"]
                    or not np.allclose(rows @ rows.T, np.eye(len(rows)), atol=1e-7, rtol=0)):
                raise ValueError(f"{group}: excluded force basis must have orthonormal rows")
            proj = rows.reshape(-1, first["natoms"], 3)
        geometries = defaultdict(list)
        for i, f in enumerate(members):
            geometry = None if phase_energy else f.get("response_geometry")
            geometries[geometry].append(i)
        if None in geometries and len(geometries) > 1:
            raise ValueError(
                f"{group}: specify response_geometry on every frame or none"
            )
        for indices in geometries.values():
            local_weights = weights[indices]
            if not single_mforce and abs(local_weights.sum()) > 1e-12 * abs(local_weights).sum():
                raise ValueError(
                    f"{group}: coefficients must cancel within each geometry"
                )
            reference = members[indices[0]]
            for index in indices:
                f = members[index]
                for key, shape in (
                    ("positions", (first["natoms"], 3)),
                    ("cell", (3, 3)),
                ):
                    if (
                        np.shape(f[key]) != shape
                        or not np.isfinite(f[key]).all()
                        or (not phase_energy and (kind != "torque_slope" or key == "cell")
                            and not np.allclose(f[key], reference[key], atol=1e-7, rtol=0))
                    ):
                        raise ValueError(f"{group}: inconsistent fixed geometry")
        if kind == "torque_slope":
            a, b = members
            if np.array_equal(a["positions"], b["positions"]):
                raise ValueError(f"{group}: torque_slope requires displaced positions")
            if (np.shape(a.get("spins")) != (first["natoms"], 3)
                    or np.shape(b.get("spins")) != np.shape(a["spins"])
                    or not np.allclose(a["spins"], b["spins"], atol=1e-7, rtol=0)):
                raise ValueError(f"{group}: torque_slope requires fixed spins")
            active = np.linalg.norm(a["spins"], axis=1) > 1e-7
            if active_species is not None:
                active &= np.isin(first["species"], list(active_species))
            proj = np.flatnonzero(active)
            if not len(proj):
                raise ValueError(f"{group}: torque_slope requires magnetic sites")
        elif kind == "mforce" and proj is None and active_species is not None:
            active = np.isin(first["species"], list(active_species))
            proj = np.flatnonzero(active)
            if not len(proj):
                raise ValueError(f"{group}: mforce requires magnetic sites")
        site_idx = None
        if kind == "mforce_site":
            site_idx = np.flatnonzero(np.any(proj != 0, axis=1))
        for i, f in enumerate(members):
            if not phase_energy and tuple(f["species"]) != tuple(first["species"]):
                raise ValueError(f"{group}: inconsistent atom ordering")
            eq_keys = (
                ("response_tensor", "response_exclude_basis")
                if kind in ("mforce", "mforce_site")
                else ("response_tensor", "response_mode", "response_exclude_basis")
            )
            if (
                f.get("response_observable") != first.get("response_observable")
                or float(f.get("response_scale", np.nan)) != scale
                or any(not np.array_equal(f.get(k), first.get(k)) for k in eq_keys)
                or (kind in ("mforce", "mforce_site")
                    and (f.get("response_mode") is None) != (mode is None))
            ):
                raise ValueError(
                    f"{group}: inconsistent observable, projection or scale"
                )
            member_proj = proj
            if kind in ("mforce", "mforce_site") and mode is not None:
                member_mode = np.asarray(f["response_mode"], dtype=np.float64)
                if (member_mode.shape != (first["natoms"], 3)
                        or not np.isfinite(member_mode).all()
                        or not np.any(member_mode)):
                    raise ValueError(f"{group}: invalid projection")
                if kind == "mforce_site":
                    member_sites = np.flatnonzero(np.any(member_mode != 0, axis=1))
                    if not np.array_equal(member_sites, site_idx):
                        raise ValueError(f"{group}: inconsistent mforce_site mask")
                    member_proj = (site_idx, member_mode[site_idx])
                else:
                    member_proj = member_mode
            shape = {
                "energy": (),
                "force": (f["natoms"], 3),
                "mforce": (f["natoms"], 3),
                "mforce_site": (f["natoms"], 3),
                "torque_slope": (f["natoms"], 3),
            }.get(kind)
            if (
                label not in f
                or not np.isfinite(f[label]).all()
                or (shape is not None and np.shape(f[label]) != shape)
                or (
                    kind == "pressure"
                    and (
                        np.size(f[label]) not in (6, 9)
                        or abs(np.linalg.det(f["cell"])) <= 1e-12
                    )
                )
            ):
                raise ValueError(f"{group}: missing or invalid {label} label or cell")
            if (
                np.shape(f.get("spins")) != (f["natoms"], 3)
                or not np.isfinite(f["spins"]).all()
            ):
                raise ValueError(f"{group}: invalid spins")
            spec = (group, kind, weights[i], scale, member_proj, len(members))
            profile = f.get("response_profile")
            if profile is None:
                selected.append(
                    dict(f, contrast_spec=spec, response_batch_group="g:" + group)
                )
            else:
                selected.append(
                    dict(
                        f,
                        contrast_spec=(*spec, metadata[profile]),
                        response_batch_group="p:" + profile,
                    )
                )
    return selected


def _huber_residual(x):
    """Signed square root of Huber loss, finite derivative at zero."""
    a = x.abs()
    factor = torch.where(a <= 1, torch.full_like(a, 0.5),
                         (a - 0.5) / a.square().clamp_min(1e-30))
    return x * factor.sqrt()


def profile_residual(error, reference, scale, kind, tolerance):
    """Distance to the allowed positive rescalings, in physical residual units.

    Curves separate their level and centered shape. Vectors keep their physical
    zero. Huber uses ``scale`` directly as the transition threshold, matching
    ``vector`` ((error/scale)^2 / n) for |error| <= scale and growing linearly
    as (2*|error|/scale - 1) / n beyond ``scale``. A vanishing reference has no
    gain freedom. With zero tolerance this is exactly the original scaled
    component residual.
    """
    n = error.numel()
    if kind == "huber":
        return (2.0**0.5) * _huber_residual(error.reshape(-1) / scale) / n**0.5
    if kind == "calibrated":
        ref = reference.reshape(-1)
        denom = torch.hypot(ref, torch.full_like(ref, scale))
        y, d = ref / denom, error.reshape(-1) / denom
        if n == 1:
            outside = torch.relu(d.abs() - tolerance)
        else:
            # One gain for the whole series, including its smallest points.
            power = y.square().sum()
            gain = (d.dot(y) / torch.where(power > 0, power, torch.ones_like(power)))
            outside = d - gain.clamp(-tolerance, tolerance) * y
        signed = (d + y) * y.sign()
        margin = torch.relu(min(0.5, 1 - tolerance) * y.abs() - signed)
        # Squaring the first residual gives Huber(delta=0.5).
        return torch.cat((0.5 * _huber_residual(2 * outside),
                          2**0.5 * y.abs() * margin)) / n**0.5
    if not tolerance:
        return error.reshape(-1) / (scale * n**0.5)
    delta, y = error.reshape(-1), reference.reshape(-1)
    level = delta.new_zeros(())
    if kind == "curve":
        mean = delta.mean()
        level = mean - mean.clamp(
            -tolerance * y.mean().abs(), tolerance * y.mean().abs()
        )
        delta, y = delta - mean, y - y.mean()
    # Use the original error scale when the reference is small, including zero.
    power = y.square().sum()
    safe_power = torch.where(power > 0, power, torch.ones_like(power))
    gain_delta = ((delta * y).sum() / safe_power).clamp(-tolerance, tolerance)
    return (delta - gain_delta * y + level) / (scale * n**0.5)


def contrast_residual(result, batch):
    """Equal weight per complete profile, or per unprofiled contrast."""
    terms = defaultdict(list)
    offset = 0
    for i, (spec, n) in enumerate(batch["contrasts"]):
        group, kind, weight, scale, projection, count = spec[:6]
        profile = spec[6] if len(spec) == 7 else None
        block = slice(offset, offset + n)
        if kind == "energy":
            pred, ref = result["Etot"][i], batch["energy"][i]
        elif kind == "force":
            pred, ref = result["forces"][block], batch["forces"][block]
        elif kind == "mforce":
            pred, ref = result["mforces"][block], batch["mforces"][block]
            if projection is not None and projection.ndim == 2:
                proj = torch.as_tensor(projection, dtype=pred.dtype, device=pred.device)
                pred, ref = (pred * proj).sum(), (ref * proj).sum()
                projection = None
            elif projection is not None and projection.ndim == 1:
                pred, ref = pred[projection], ref[projection]
                projection = None
        elif kind == "mforce_site":
            site_idx, site_mode = projection
            proj = torch.as_tensor(site_mode, dtype=result["mforces"].dtype, device=result["mforces"].device)
            pred = (result["mforces"][block][site_idx] * proj).sum(-1)
            ref = (batch["mforces"][block][site_idx] * proj).sum(-1)
            projection = None
        elif kind == "torque_slope":
            spins = batch["spins"][block][projection]
            pred = torch.linalg.cross(spins, result["mforces"][block][projection])
            ref = torch.linalg.cross(spins, batch["mforces"][block][projection])
            projection = None
        else:
            pred = result["virial"][block].sum(0).reshape(3, 3)
            ref = batch["virial"][i].reshape(3, 3)
            volume = 2 * batch["volumes"][i]
            pred, ref = (pred + pred.T) / volume, (ref + ref.T) / volume
        terms[group].append(
            (weight * (pred - ref), weight * ref, scale, projection, count, profile)
        )
        offset += n
    parts = []
    collected = defaultdict(list)
    for group, members in terms.items():
        _, _, scale, projection, count, profile = members[0]
        if len(members) != count:
            raise ValueError(f"{group}: incomplete contrast batch")
        error = sum(m[0] for m in members)
        ref = sum(m[1] for m in members)
        if projection is not None:
            proj = torch.as_tensor(projection, dtype=error.dtype, device=error.device)
            if proj.ndim == 3:
                rows = proj.flatten(1)
                error, ref = error.flatten(), ref.flatten()
                error = error - rows.T @ (rows @ error)
                ref = ref - rows.T @ (rows @ ref)
            else:
                error, ref = (error * proj).sum(), (ref * proj).sum()
        if profile is None:
            parts.append(error.reshape(-1) / (scale * error.numel() ** 0.5))
        else:
            collected[profile].append((error.reshape(-1), ref.reshape(-1), scale))
    for (name, kind, tolerance, count), group in collected.items():
        if len(group) != count:
            raise ValueError(f"{name}: incomplete response profile")
        if kind == "curve" and any(e.numel() != 1 for e, _, _ in group):
            raise ValueError(f"{name}: curve observations must be scalar")
        errors, refs, scales = zip(*group)
        parts.append(
            profile_residual(
                torch.cat(errors), torch.cat(refs), scales[0], kind, tolerance
            )
        )
    return torch.cat(parts) / len(parts) ** 0.5
