"""FP32 64-input, 30-hidden-unit element-conditioned fitting network."""
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice


@triton.jit
def atomic_fit(x, types, w, b, u, energy, fp, hidden, ae, af, dx, dz, v_out, du,
               species: tl.constexpr, backward: tl.constexpr):
    i = tl.program_id(0)
    t = tl.load(types + i)
    valid = (t >= 0) & (t < species)
    tl.device_assert(valid, "invalid atomic type for fitting network")
    t = tl.where(valid, t, 0).to(tl.int32)
    d = tl.arange(0, 64)
    h = tl.arange(0, 32)
    weight = tl.load(w + (t * 64 + d[:, None]) * 30 + h[None, :], h[None, :] < 30, 0.)
    amplitude = tl.load(u + t * 30 + h, h < 30, 0.)
    if backward:
        # The force loss sends a gradient through the energy's descriptor derivative.
        a = tl.load(ae + i)
        f = tl.load(af + i * 64 + d)
        z = tl.load(hidden + i * 30 + h, h < 30, 0.)
        slope = 1. - z * z
        projected = tl.sum(weight * f[:, None], 0)
        v = amplitude * slope
        delta = v * (a - 2. * z * projected)
        tl.store(dx + i * 64 + d, tl.sum(weight * delta[None, :], 1))
        tl.store(dz + i * 30 + h, delta, h < 30)
        tl.store(v_out + i * 30 + h, v, h < 30)
        tl.store(du + i * 30 + h, a * z + projected * slope, h < 30)
    else:
        features = tl.load(x + i * 64 + d)
        bias = tl.load(b + t * 30 + h, h < 30, 0.)
        z = libdevice.tanh(tl.sum(weight * features[:, None], 0) - bias)
        v = amplitude * (1. - z * z)
        tl.store(energy + i, tl.sum(amplitude * z, 0))
        tl.store(fp + i * 64 + d, tl.sum(weight * v[None, :], 1))
        tl.store(hidden + i * 30 + h, z, h < 30)


@triton.jit
def reduce_parameters(order, starts, x, af, dz, v, du, dw, db, dout,
                      K: tl.constexpr, D: tl.constexpr, H: tl.constexpr):
    tile, t = tl.program_id(0), tl.program_id(1)
    d = (tile // triton.cdiv(30, H)) * D + tl.arange(0, D)
    h = (tile % triton.cdiv(30, H)) * H + tl.arange(0, H)
    start = tl.load(starts + t).to(tl.int32)
    end = tl.load(starts + t + 1).to(tl.int32)
    weight_grad = tl.full((D, H), 0., tl.float32)
    bias_grad = tl.full((H,), 0., tl.float32)
    amplitude_grad = tl.full((H,), 0., tl.float32)
    for pos in range(start, end, K):
        row = pos + tl.arange(0, K)
        live = row < end
        n = tl.load(order + row, live, 0).to(tl.int32)
        features = tl.load(x + n[:, None] * 64 + d[None, :], live[:, None], 0.)
        f = tl.load(af + n[:, None] * 64 + d[None, :], live[:, None], 0.)
        hidden_index = n[:, None] * 30 + h[None, :]
        mask = live[:, None] & (h[None, :] < 30)
        delta = tl.load(dz + hidden_index, mask, 0.)
        weighted_slope = tl.load(v + hidden_index, mask, 0.)
        weight_grad += tl.sum(features[:, :, None] * delta[:, None, :] + f[:, :, None] * weighted_slope[:, None, :], 0)
        if tile < triton.cdiv(30, H):
            amplitude_grad += tl.sum(tl.load(du + hidden_index, mask, 0.), 0)
            bias_grad -= tl.sum(delta, 0)
    tl.store(dw + (t * 64 + d[:, None]) * 30 + h[None, :], weight_grad, h[None, :] < 30)
    if tile < triton.cdiv(30, H):
        tl.store(db + t * 30 + h, bias_grad, h < 30)
        tl.store(dout + t * 30 + h, amplitude_grad, h < 30)
