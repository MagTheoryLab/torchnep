"""Apply one ordered-pair coefficient table to radial basis values and slopes."""
import triton
import triton.language as tl


@triton.jit
def project_pair(basis, slope, pairs, coeff, value, derivative, edges,
                 TYPES: tl.constexpr, CHANNELS: tl.constexpr, BLOCK_CHANNELS: tl.constexpr, BLOCK_EDGES: tl.constexpr):
    edge = tl.program_id(0) * BLOCK_EDGES + tl.arange(0, BLOCK_EDGES)
    channel = tl.arange(0, BLOCK_CHANNELS)
    k = tl.arange(0, 16)
    raw_pair = tl.load(pairs + edge, edge < edges, 0)
    valid_pair = (raw_pair >= 0) & (raw_pair < TYPES * TYPES)
    tl.device_assert(valid_pair, "invalid ordered type pair")
    pair = tl.where(valid_pair, raw_pair, 0).to(tl.int32)
    offset = edge[:, None] * 9 + k[None, :]
    valid_basis = (edge[:, None] < edges) & (k[None, :] < 9)
    b = tl.load(basis + offset, valid_basis, 0.)
    db = tl.load(slope + offset, valid_basis, 0.)
    row = pair[:, None, None] * CHANNELS + channel[None, :, None]
    weights = tl.load(coeff + row * 9 + k[None, None, :],
                      (channel[None, :, None] < CHANNELS) & (k[None, None, :] < 9), 0.)
    output = edge[:, None] * CHANNELS + channel[None, :]
    valid = (edge[:, None] < edges) & (channel[None, :] < CHANNELS)
    tl.store(value + output, tl.sum(weights * b[:, None, :], 2), valid)
    tl.store(derivative + output, tl.sum(weights * db[:, None, :], 2), valid)


@triton.jit
def _weight(structural, magnetic, pair, channel, k, ANGULAR: tl.constexpr):
    s = (5 * pair[:, None] + channel[None, :]) * 9 + k
    if ANGULAR:
        return tl.load(structural + s, channel[None, :] < 5, 0.)
    m = (3 * pair[:, None] + channel[None, :] - 5) * 9 + k
    return tl.where(channel[None, :] < 5,
                    tl.load(structural + s, channel[None, :] < 5, 0.),
                    tl.load(magnetic + m, channel[None, :] >= 5, 0.))


@triton.jit
def project_from_distance(rij, pairs, structural, magnetic, value_s, slope_s, value_m,
                          slope_m, factors, edges, TYPES: tl.constexpr, RC: tl.constexpr,
                          BLOCK: tl.constexpr, ANGULAR: tl.constexpr = False):
    edge = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    live = edge < edges
    channel = tl.arange(0, 8)
    raw = tl.load(pairs + edge, live, 0)
    valid = (raw >= 0) & (raw < TYPES * TYPES)
    tl.device_assert(valid, "invalid ordered type pair")
    pair = tl.where(valid, raw, 0).to(tl.int32)
    rx = tl.load(rij + 3 * edge, live, 0.)
    ry = tl.load(rij + 3 * edge + 1, live, 0.)
    rz = tl.load(rij + 3 * edge + 2, live, 0.)
    radius = tl.sqrt(rx * rx + ry * ry + rz * rz)
    angle = (3.141592653589793 * radius) * (1. / RC)
    cutoff = .5 * tl.cos(angle) + .5
    dcutoff = (-.5 * 3.141592653589793 / RC) * tl.sin(angle)
    u = radius * (1. / RC) - 1.
    x = 2. * u * u - 1.
    dx = (4. * u) * (1. / RC)
    tl.store(factors + edge * 4, x, live)
    tl.store(factors + edge * 4 + 1, dx, live)
    tl.store(factors + edge * 4 + 2, cutoff, live)
    tl.store(factors + edge * 4 + 3, dcutoff, live)

    # Clenshaw recurrence for sum_k w_k (T_k(x) + 1)/2 and its derivative.
    w0 = _weight(structural, magnetic, pair, channel, 0, ANGULAR)
    total = w0
    b1 = tl.full((BLOCK, 8), 0, tl.float32)
    b2, d1, d2 = b1, b1, b1
    for j in tl.static_range(8):
        w = _weight(structural, magnetic, pair, channel, 8 - j, ANGULAR)
        total += w
        b = w + 2 * x[:, None] * b1 - b2
        db = 2 * b1 + 2 * x[:, None] * d1 - d2
        b2, b1 = b1, b
        d2, d1 = d1, db
    core = .5 * (total + w0 + x[:, None] * b1 - b2)
    value = core * cutoff[:, None]
    slope = core * dcutoff[:, None] + .5 * (b1 + x[:, None] * d1 - d2) * (dx * cutoff)[:, None]
    si = edge[:, None] * 5 + channel[None, :]
    mi = edge[:, None] * 3 + channel[None, :] - 5
    slive = live[:, None] & (channel[None, :] < 5)
    mlive = live[:, None] & (channel[None, :] >= 5)
    tl.store(value_s + si, value, slive)
    tl.store(slope_s + si, slope, slive)
    if ANGULAR:
        inv = 1.0 / radius
        tl.store(value_m + edge, inv, live)
        _store_l4(slope_m, edge, live, rx * inv, ry * inv, rz * inv)
    else:
        tl.store(value_m + mi, value, mlive)
        tl.store(slope_m + mi, slope, mlive)

@triton.jit
def _store_l4(out, edge, live, x, y, z):
    lane = tl.arange(0, 32)
    order = tl.where(lane < 3, 1, tl.where(lane < 8, 2, tl.where(lane < 15, 3, 4)))
    offset = lane + 1 - order * order
    m = (offset + 1) // 2
    imaginary = (offset > 0) & (offset % 2 == 0)
    z2 = z * z
    z3 = z2 * z
    z4 = z3 * z
    z = z[:, None]
    z2, z3, z4 = z2[:, None], z3[:, None], z4[:, None]
    m = m[None, :]
    # Z_COEFFICIENT's four rows, evaluated in increasing powers of z.
    p1 = tl.where(m == 0, z, 1.)
    p2 = tl.where(m == 0, -1. + 3.*z2, tl.where(m == 1, z, 1.))
    p3 = tl.where(m == 0, -3.*z + 5.*z3, tl.where(m == 1, -1. + 5.*z2, tl.where(m == 2, z, 1.)))
    p4 = tl.where(m == 0, 3. - 30.*z2 + 35.*z4, tl.where(m == 1, -3.*z + 7.*z3,
                  tl.where(m == 2, -1. + 7.*z2, tl.where(m == 3, z, 1.))))
    order = order[None, :]
    polynomial = tl.where(order == 1, p1, tl.where(order == 2, p2, tl.where(order == 3, p3, p4)))
    real, imag = x, y
    azimuth = tl.full((x.shape[0], 32), 1., tl.float32)
    for degree in tl.static_range(1, 5):
        azimuth = tl.where(m == degree, tl.where(imaginary[None, :], imag[:, None], real[:, None]), azimuth)
        real, imag = x*real - y*imag, x*imag + y*real
    tl.store(out + edge[:, None]*24 + lane[None, :], polynomial * azimuth,
             live[:, None] & (lane[None, :] < 24))
