"""Angular edge force and parameter adjoints on fixed geometry."""

import triton
import triton.language as tl


@triton.jit
def _basis_derivative(basis, map_index, map_factor, lane, offset: tl.constexpr, BLOCK_EDGES: tl.constexpr):
    j0 = tl.load(map_index + offset + lane)
    j1 = tl.load(map_index + offset + 32 + lane)
    c0 = tl.load(map_factor + offset + lane)
    c1 = tl.load(map_factor + offset + 32 + lane)
    return (
        tl.gather(basis, tl.broadcast_to(j0[None, :], (BLOCK_EDGES, 32)), 1) * c0[None, :]
        + tl.gather(basis, tl.broadcast_to(j1[None, :], (BLOCK_EDGES, 32)), 1) * c1[None, :]
    )


@triton.jit
def edge_force(
    pi,
    rij,
    inv,
    values,
    weights,
    radial,
    radial_prime,
    map_index,
    map_factor,
    out,
    edges,
    BLOCK_EDGES: tl.constexpr,
):
    edge = tl.program_id(0) * BLOCK_EDGES + tl.arange(0, BLOCK_EDGES)
    channel = tl.arange(0, 32)
    live_edge = edge < edges
    live_channel = (channel[None, :] < 24) & live_edge[:, None]
    center = tl.load(pi + edge, live_edge, 0).to(tl.int32)
    harmonic = tl.load(values + 24 * edge[:, None] + channel[None, :], live_channel, 0.0)
    basis = tl.where(channel[None, :] == 24, 1.0, harmonic)
    angular_weight = tl.full((BLOCK_EDGES, 32), 0, tl.float32)
    radial_weight = tl.full((BLOCK_EDGES, 32), 0, tl.float32)
    for radial_channel in tl.static_range(5):
        weight = tl.load(
            weights + center[:, None] * 120 + radial_channel * 24 + channel[None, :], live_channel, 0.0
        )
        angular_weight += weight * tl.load(radial + edge * 5 + radial_channel, live_edge, 0.0)[:, None]
        radial_weight += weight * tl.load(radial_prime + edge * 5 + radial_channel, live_edge, 0.0)[:, None]
    gx = tl.sum(angular_weight * _basis_derivative(basis, map_index, map_factor, channel, 0, BLOCK_EDGES), 1)
    gy = tl.sum(angular_weight * _basis_derivative(basis, map_index, map_factor, channel, 64, BLOCK_EDGES), 1)
    gz = tl.sum(
        angular_weight * _basis_derivative(basis, map_index, map_factor, channel, 128, BLOCK_EDGES), 1
    )
    inv_length = tl.load(inv + edge, live_edge, 0.0)
    x = tl.load(rij + 3 * edge, live_edge, 0.0) * inv_length
    y = tl.load(rij + 3 * edge + 1, live_edge, 0.0) * inv_length
    z = tl.load(rij + 3 * edge + 2, live_edge, 0.0) * inv_length
    radial_component = tl.sum(radial_weight * harmonic, 1) - (x * gx + y * gy + z * gz) * inv_length
    tl.store(out + 3 * edge, x * radial_component + inv_length * gx, live_edge)
    tl.store(out + 3 * edge + 1, y * radial_component + inv_length * gy, live_edge)
    tl.store(out + 3 * edge + 2, z * radial_component + inv_length * gz, live_edge)


@triton.jit
def edge_adjoint(
    pi,
    rij,
    inv,
    values,
    weights,
    pull,
    map_index,
    map_factor,
    angular_pull,
    radial_pull,
    grad_radial,
    grad_radial_prime,
    edges,
    BLOCK_EDGES: tl.constexpr,
):
    edge = tl.program_id(0) * BLOCK_EDGES + tl.arange(0, BLOCK_EDGES)
    channel = tl.arange(0, 32)
    live_edge = edge < edges
    live_channel = (channel[None, :] < 24) & live_edge[:, None]
    center = tl.load(pi + edge, live_edge, 0).to(tl.int32)
    # Resolve cancellation in the tangent-plane projection before reducing the weight gradients.
    inv_length = tl.load(inv + edge, live_edge, 0.0).to(tl.float64)
    x = tl.load(rij + 3 * edge, live_edge, 0.0).to(tl.float64) * inv_length
    y = tl.load(rij + 3 * edge + 1, live_edge, 0.0).to(tl.float64) * inv_length
    z = tl.load(rij + 3 * edge + 2, live_edge, 0.0).to(tl.float64) * inv_length
    dx = tl.load(pull + 3 * edge, live_edge, 0.0).to(tl.float64)
    dy = tl.load(pull + 3 * edge + 1, live_edge, 0.0).to(tl.float64)
    dz = tl.load(pull + 3 * edge + 2, live_edge, 0.0).to(tl.float64)
    normal_pull = x * dx + y * dy + z * dz
    harmonic = tl.load(values + 24 * edge[:, None] + channel[None, :], live_channel, 0.0)
    basis = tl.where(channel[None, :] == 24, 1.0, harmonic)
    angular = (
        _basis_derivative(basis, map_index, map_factor, channel, 0, BLOCK_EDGES)
        * ((dx - normal_pull * x) * inv_length)[:, None]
        + _basis_derivative(basis, map_index, map_factor, channel, 64, BLOCK_EDGES)
        * ((dy - normal_pull * y) * inv_length)[:, None]
        + _basis_derivative(basis, map_index, map_factor, channel, 128, BLOCK_EDGES)
        * ((dz - normal_pull * z) * inv_length)[:, None]
    )
    distance = harmonic * normal_pull[:, None]
    tl.store(angular_pull + edge[:, None] * 24 + channel[None, :], angular, live_channel)
    tl.store(radial_pull + edge[:, None] * 24 + channel[None, :], distance, live_channel)
    for radial_channel in tl.static_range(5):
        weight = tl.load(
            weights + center[:, None] * 120 + radial_channel * 24 + channel[None, :], live_channel, 0.0
        )
        tl.store(grad_radial + edge * 5 + radial_channel, tl.sum(weight * angular, 1), live_edge)
        tl.store(grad_radial_prime + edge * 5 + radial_channel, tl.sum(weight * distance, 1), live_edge)


@triton.jit
def center_adjoint(
    order, starts, radial, radial_prime, angular_pull, radial_pull, out, BLOCK_EDGES: tl.constexpr, ORDERED: tl.constexpr = False
):
    center = tl.program_id(0)
    radial_channel = tl.program_id(1)
    channel = tl.arange(0, 32)
    k = tl.arange(0, BLOCK_EDGES)
    start = tl.load(starts + center).to(tl.int32)
    stop = tl.load(starts + center + 1).to(tl.int32)
    value = tl.full((BLOCK_EDGES, 32), 0, tl.float32)
    for t in range(start, stop, BLOCK_EDGES):
        active = k + t < stop
        edge = k + t if ORDERED else tl.load(order + k + t, active, 0).to(tl.int32)
        live = active[:, None] & (channel[None, :] < 24)
        angular = tl.load(angular_pull + edge[:, None] * 24 + channel[None, :], live, 0.0)
        distance = tl.load(radial_pull + edge[:, None] * 24 + channel[None, :], live, 0.0)
        value += (
            angular * tl.load(radial + edge * 5 + radial_channel, active, 0.0)[:, None]
            + distance * tl.load(radial_prime + edge * 5 + radial_channel, active, 0.0)[:, None]
        )
    tl.store(out + center * 120 + radial_channel * 24 + channel, tl.sum(value, 0), channel < 24)
