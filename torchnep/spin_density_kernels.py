"""FP32 L2/O2 density contractions for the compiled training graph."""
import triton
import triton.language as tl


@triton.jit
def center_sum(order, starts, pj, r, y, phi, ar, ay, ap, out, edges, atoms,
               ADJOINT: tl.constexpr, E: tl.constexpr, K: tl.constexpr, ORDERED: tl.constexpr = False):
    center = tl.program_id(0)
    k = tl.program_id(1) * K + tl.arange(0, K)
    # Flatten radial channel, geometry harmonic, and spin primitive in model order.
    c, g, p = k // 90, k // 10 % 9, k % 10
    start = tl.load(starts + center).to(tl.int32)
    end = tl.load(starts + center + 1).to(tl.int32)
    tl.device_assert((0 <= start) & (start <= end) & (end <= edges), "invalid center offsets")
    start, end = tl.maximum(start, 0), tl.minimum(end, edges)
    slot = tl.arange(0, E)
    acc = tl.full((E, K), 0, tl.float32)
    for base in range(start, end, E):
        live = base + slot < end
        edge = base + slot if ORDERED else tl.load(order + base + slot, live, 0).to(tl.int32)
        live = live & (edge >= 0) & (edge < edges)
        neighbor = tl.load(pj + edge, live, 0).to(tl.int32)
        live = live & (neighbor >= 0) & (neighbor < atoms)
        mask = live[:, None] & (k[None, :] < 270)
        radial = tl.load(r + edge[:, None] * 3 + c[None, :], mask, 0)
        geom = tl.load(y + edge[:, None] * 9 + g[None, :], mask, 0)
        spin = tl.load(phi + neighbor[:, None] * 10 + p[None, :], mask, 0)
        if ADJOINT:
            # Differentiate r * Y * phi along all three upstream directions.
            dr = tl.load(ar + edge[:, None] * 3 + c[None, :], mask, 0)
            dy = tl.load(ay + edge[:, None] * 9 + g[None, :], mask, 0)
            dp = tl.load(ap + neighbor[:, None] * 10 + p[None, :], mask, 0)
            acc += (dr * geom + radial * dy) * spin + radial * geom * dp
        else:
            acc += radial * geom * spin
    tl.store(out + center * 270 + k, tl.sum(acc, 0), k < 270)


@triton.jit
def edge_sum(pi, pj, r, y, phi, gd, ay, ap, gr, gy, gp, edges, atoms,
             RADIAL_ONLY: tl.constexpr, ADJOINT: tl.constexpr, T: tl.constexpr):
    e = tl.program_id(0) * T + tl.arange(0, T)
    live = e < edges
    i = tl.load(pi + e, live, 0).to(tl.int32)
    j = tl.load(pj + e, live, 0).to(tl.int32)
    live = live & (i >= 0) & (i < atoms) & (j >= 0) & (j < atoms)
    g, p = tl.arange(0, 16), tl.arange(0, 16)
    geom = tl.load(y + 9 * e[:, None] + g[None, :], live[:, None] & (g[None, :] < 9), 0)
    spin = tl.load(phi + 10 * j[:, None] + p[None, :], live[:, None] & (p[None, :] < 10), 0)
    if ADJOINT:
        dy = tl.load(ay + 9 * e[:, None] + g[None, :], live[:, None] & (g[None, :] < 9), 0)
        dp = tl.load(ap + 10 * j[:, None] + p[None, :], live[:, None] & (p[None, :] < 10), 0)
        weight = dy[:, :, None] * spin[:, None, :] + geom[:, :, None] * dp[:, None, :]
    sy = tl.full((T, 16), 0, tl.float32)
    sp = tl.full((T, 16), 0, tl.float32)
    for c in tl.static_range(3):
        d = tl.load(gd + (i[:, None, None] * 3 + c) * 90 + g[None, :, None] * 10 + p[None, None, :],
                    live[:, None, None] & (g[None, :, None] < 9) & (p[None, None, :] < 10), 0)
        if ADJOINT:
            sr = tl.sum(tl.sum(d * weight, 2), 1)
        else:
            ds = tl.sum(d * spin[:, None, :], 2)
            sr = tl.sum(ds * geom, 1)
            if not RADIAL_ONLY:
                radial = tl.load(r + e * 3 + c, live, 0)
                sy += radial[:, None] * ds
                sp += radial[:, None] * tl.sum(d * geom[:, :, None], 1)
        tl.store(gr + 3 * e + c, sr, live)
    if not RADIAL_ONLY:
        tl.store(gy + 9 * e[:, None] + g[None, :], sy, live[:, None] & (g[None, :] < 9))
        tl.atomic_add(gp + 10 * j[:, None] + p[None, :], sp, live[:, None] & (p[None, :] < 10), sem="relaxed")


@triton.jit
def _rank(key, lengths, ranks, edges, atoms, T: tl.constexpr):
    e = tl.program_id(0) * T + tl.arange(0, T)
    live = e < edges
    i = tl.load(key + e, live, 0)
    live = live & (i >= 0) & (i < atoms)
    rank = tl.atomic_add(lengths + i, 1, live, sem="relaxed")
    tl.store(ranks + e, rank, live)


@triton.jit
def _pack(key, ranks, starts, order, edges, atoms, T: tl.constexpr):
    e = tl.program_id(0) * T + tl.arange(0, T)
    live = e < edges
    i = tl.load(key + e, live, 0)
    live = live & (i >= 0) & (i < atoms)
    base = tl.load(starts + i, live, 0)
    rank = tl.load(ranks + e, live, 0)
    tl.store(order + base + rank, e, live)
