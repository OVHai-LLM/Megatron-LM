"""Fused geodesic residual update (DragonGeodesicNorm) for training: vLLM's forward kernel + a fused backward.

Forward: ``_geodesic_norm_kernel`` is a verbatim copy of vLLM's kernel (vllm/model_executor/models/olala.py,
branch olala-v0.33), launched the same way (one program per token row, BLOCK = next_pow2(D), num_warps = 2,
inv_depth = 1 / depth as a Python float). Training and rollouts therefore compute the residual stream with the same
arithmetic, bit for bit: one less source of train / inference mismatch for RL. The math is the eager reference
(``DragonGeodesicNorm._forward_reference``) with ``||g - c x||^2`` expanded as ``||g||^2 - 2c (x.g) + c^2 ||x||^2``
(one pass over the row) and the division by the depth replaced by a multiplication by its inverse.

Backward: one program per row reloads x, g and dy, recomputes the row scalars of the forward and writes dx and dg
(the scalar chain is derived by hand, see ``_geodesic_bwd_kernel``); d(scale) and d(bias) are reduced from per-row
partials (deterministic). Only x and g are saved for the backward.

    xx = |x|^2, xg = x.g, gg = |g|^2, c = xg / max(xx, 1e-12)
    T  = max(sqrt(max(gg - 2c xg + c^2 xx, 0)), 1e-8)            (|g - c x|, the tangent norm)
    Rs = max(sqrt(xx), 1e-6)
    th = min((min(T / Rs, clamp) * scale + bias) * inv_depth, clamp)
    out = x cos(th) + (g - c x) * Rs sin(th) / T

DRAGON_GEODESIC_TRITON=0 falls back to the torch.compile'd eager reference.
"""

import torch
import triton
import triton.language as tl


# ---- verbatim copy of vLLM olala.py `_geodesic_norm_kernel` (do not edit: bitwise parity with inference) ----
@triton.jit
def _geodesic_norm_kernel(
    x_ptr,
    g_ptr,
    out_ptr,
    scale_ptr,
    bias_ptr,
    inv_depth,
    clamp_val,
    D,
    stride_x,
    stride_g,
    stride_o,
    BLOCK: tl.constexpr,
):
    """Fused geodesic residual update, one program per token row.

    A single load of ``x``/``g``, fp32 reductions and a single store replace
    the ~15 small elementwise/reduction kernels of the eager reference, which
    otherwise dominate decode launch overhead at two calls per layer. Uses
    ``||g - c*x||² = ||g||² - 2c(x·g) + c²||x||²`` to avoid a second pass.
    """
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)

    xx = tl.sum(x * x, axis=0)
    xg = tl.sum(x * g, axis=0)
    gg = tl.sum(g * g, axis=0)

    coeff = xg / tl.maximum(xx, 1e-12)
    tangent_sq = gg - 2.0 * coeff * xg + coeff * coeff * xx
    safe_tangent = tl.maximum(tl.sqrt(tl.maximum(tangent_sq, 0.0)), 1e-8)
    R = tl.sqrt(xx)
    safe_R = tl.maximum(R, 1e-6)

    scale = tl.load(scale_ptr).to(tl.float32)
    bias = tl.load(bias_ptr).to(tl.float32)
    theta = tl.minimum(safe_tangent / safe_R, clamp_val)
    # Inductor passes the Python-float args as fp64; keep the row update fp32
    # (fp64 is ~4x slower here, far more on GPUs with little fp64 throughput).
    theta = tl.minimum((theta * scale + bias) * inv_depth, clamp_val).to(tl.float32)

    out = x * tl.cos(theta) + (g - coeff * x) * (safe_R * tl.sin(theta) / safe_tangent)
    tl.store(
        out_ptr + row * stride_o + offs,
        out.to(out_ptr.dtype.element_ty),
        mask=mask,
    )
# ---- end of the vLLM copy ----


@triton.jit
def _geodesic_bwd_kernel(
    x_ptr, g_ptr, dy_ptr, dx_ptr, dg_ptr, dscale_ptr, dbias_ptr, scale_ptr, bias_ptr,
    inv_depth, clamp_val, D, stride_x, stride_g, stride_dy, stride_dx, stride_dg,
    BLOCK: tl.constexpr,
):
    """dx, dg of one row, and the row's partial d(scale), d(bias). The clamp masks reproduce autograd on the eager
    reference: no gradient when the clamp is active, including the tie u == clamp (which is exact for every row whose
    theta0 is clamped when scale = 1, bias = 0, depth = 1, i.e. the first layer at init)."""
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK)
    mask = offs < D
    x = tl.load(x_ptr + row * stride_x + offs, mask=mask, other=0.0).to(tl.float32)
    g = tl.load(g_ptr + row * stride_g + offs, mask=mask, other=0.0).to(tl.float32)
    dy = tl.load(dy_ptr + row * stride_dy + offs, mask=mask, other=0.0).to(tl.float32)

    xx = tl.sum(x * x, axis=0)
    xg = tl.sum(x * g, axis=0)
    gg = tl.sum(g * g, axis=0)
    yx = tl.sum(dy * x, axis=0)
    yg = tl.sum(dy * g, axis=0)

    # forward scalars (same expressions as the forward kernel)
    xxs = tl.maximum(xx, 1e-12)
    c = xg / xxs
    t2 = gg - 2.0 * c * xg + c * c * xx
    sq = tl.sqrt(tl.maximum(t2, 0.0))
    T = tl.maximum(sq, 1e-8)
    R = tl.sqrt(xx)
    Rs = tl.maximum(R, 1e-6)
    scale = tl.load(scale_ptr).to(tl.float32)
    bias = tl.load(bias_ptr).to(tl.float32)
    r0 = T / Rs
    th0 = tl.minimum(r0, clamp_val)
    u = (th0 * scale + bias) * inv_depth
    th = tl.minimum(u, clamp_val)
    cs = tl.cos(th)
    sn = tl.sin(th)
    K = Rs * sn / T
    A = cs - c * K                       # out = A x + K g

    # scalar chain
    dK = yg - c * yx
    dc = -K * yx
    dth = -sn * yx + dK * Rs * cs / T
    dRs = dK * sn / T
    dT = -dK * K / T
    du = tl.where(u < clamp_val, dth, 0.0)
    dth0 = du * scale * inv_depth
    tl.store(dscale_ptr + row, du * th0 * inv_depth)
    tl.store(dbias_ptr + row, du * inv_depth)
    m0 = r0 < clamp_val
    dT += tl.where(m0, dth0 / Rs, 0.0)
    dRs += tl.where(m0, -dth0 * T / (Rs * Rs), 0.0)
    dt2 = tl.where((sq >= 1e-8) & (t2 > 0.0), dT / (2.0 * T), 0.0)
    dxx = tl.where(R >= 1e-6, dRs / (2.0 * Rs), 0.0)
    dgg = dt2
    dxg = -2.0 * c * dt2
    dc += dt2 * (2.0 * c * xx - 2.0 * xg)
    dxx += dt2 * c * c
    dxg += dc / xxs
    dxx += tl.where(xx >= 1e-12, -dc * c / xxs, 0.0)

    dx = A * dy + (2.0 * dxx) * x + dxg * g
    dg = K * dy + dxg * x + (2.0 * dgg) * g
    tl.store(dx_ptr + row * stride_dx + offs, dx.to(dx_ptr.dtype.element_ty), mask=mask)
    tl.store(dg_ptr + row * stride_dg + offs, dg.to(dg_ptr.dtype.element_ty), mask=mask)


def _rows(t, D):
    t = t if t.stride(-1) == 1 else t.contiguous()
    try:
        return t.view(-1, D)
    except RuntimeError:
        return t.contiguous().view(-1, D)


class GeodesicNormFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, g, scale, bias, inv_depth: float, clamp: float):
        D = x.shape[-1]
        x2, g2 = _rows(x, D), _rows(g, D)
        out = torch.empty(x2.shape, dtype=x.dtype, device=x.device)
        M = x2.shape[0]
        if M:
            _geodesic_norm_kernel[(M,)](
                x2, g2, out, scale, bias, inv_depth, clamp, D, x2.stride(0), g2.stride(0), out.stride(0),
                BLOCK=triton.next_power_of_2(D), num_warps=2,
            )
        ctx.save_for_backward(x2, g2, scale, bias)
        ctx.inv_depth, ctx.clamp, ctx.shape = inv_depth, clamp, x.shape
        return out.view(x.shape)

    @staticmethod
    def backward(ctx, dy):
        x2, g2, scale, bias = ctx.saved_tensors
        D = x2.shape[-1]
        dy2 = _rows(dy, D)
        M = x2.shape[0]
        dx = torch.empty_like(x2)
        dg = torch.empty(g2.shape, dtype=g2.dtype, device=g2.device)
        part = torch.empty(2, M, dtype=torch.float32, device=x2.device)
        if M:
            _geodesic_bwd_kernel[(M,)](
                x2, g2, dy2, dx, dg, part[0], part[1], scale, bias, ctx.inv_depth, ctx.clamp, D,
                x2.stride(0), g2.stride(0), dy2.stride(0), dx.stride(0), dg.stride(0),
                BLOCK=triton.next_power_of_2(D), num_warps=4,
            )
        sums = part.sum(dim=1)
        dscale = sums[0].to(scale.dtype).reshape(scale.shape) if ctx.needs_input_grad[2] else None
        dbias = sums[1].to(bias.dtype).reshape(bias.shape) if ctx.needs_input_grad[3] else None
        return dx.view(ctx.shape), dg.view(ctx.shape), dscale, dbias, None, None


def geodesic_norm(x, g, scale, bias, depth: int, clamp: float):
    """out = geodesic(x, g) with vLLM's forward arithmetic (inv_depth = 1 / depth as a Python float)."""
    return GeodesicNormFunction.apply(x, g, scale, bias, 1.0 / depth, clamp)
