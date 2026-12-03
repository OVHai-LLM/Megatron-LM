"""Fused Mamba-3 decay / step-size prologue (DRAGON_M3_FUSED_ADT=1, default).

Eager (megatron/core/dragon/dragon_mamba3.py):
    _A  = clamp(-softplus(A.float()), max=-A_floor)
    DT  = softplus(dt.float() + dt_bias)
    ADT = _A * DT
8 elementwise kernels in the forward and ~12 in the backward per layer and microbatch, each launch-bound. Here: one
kernel forward, one kernel backward (+ one small reduction for d dt_bias). Same formulas, libdevice exp / log1p and
IEEE division as PyTorch's softplus kernels: ADT, DT, dA and d dt are bitwise the same as eager; d dt_bias is summed
in fp32 in a different order (last-bit differences).
"""

import os

import torch

FUSED_ADT = os.environ.get("DRAGON_M3_FUSED_ADT", "1") == "1"

try:
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit
    def _softplus(x):
        # torch: x > 20 ? x : log1p(exp(x))   (beta 1, threshold 20)
        return tl.where(x > 20.0, x, libdevice.log1p(libdevice.exp(x)))

    @triton.jit
    def _adt_fwd_kernel(A, DT, BIAS, ADT, DTO, H, L, a_max, BL: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)  # b * H + h
        h = row % H
        offs = tl.program_id(1) * BL + tl.arange(0, BL)
        m = offs < L
        a = tl.load(A + row * L + offs, mask=m, other=0.0).to(tl.float32)
        d = tl.load(DT + row * L + offs, mask=m, other=0.0).to(tl.float32)
        bias = tl.load(BIAS + h).to(tl.float32)
        na = -_softplus(a)
        na = tl.where(na > a_max, a_max, na)  # clamp(max=a_max) (inputs are finite)
        dts = _softplus(d + bias)
        tl.store(ADT + row * L + offs, na * dts, mask=m)
        tl.store(DTO + row * L + offs, dts, mask=m)

    @triton.jit
    def _softplus_bwd(g, x):
        # torch softplus_backward: x > 20 ? g : g * z / (z + 1), z = exp(x)
        z = libdevice.exp(x)
        return tl.where(x > 20.0, g, tl.math.div_rn(g * z, z + 1.0))

    @triton.jit
    def _adt_bwd_kernel(A, DT, BIAS, GADT, GDTO, DA, DDT, DBIAS_PART, H, L, a_max,
                        HAS_GADT: tl.constexpr, HAS_GDTO: tl.constexpr, BL: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        blk = tl.program_id(1)
        h = row % H
        offs = blk * BL + tl.arange(0, BL)
        m = offs < L
        a = tl.load(A + row * L + offs, mask=m, other=0.0).to(tl.float32)
        d = tl.load(DT + row * L + offs, mask=m, other=0.0).to(tl.float32)
        bias = tl.load(BIAS + h).to(tl.float32)
        x = d + bias
        dts = _softplus(x)
        spa = _softplus(a)
        na = -spa
        if HAS_GADT:
            gadt = tl.load(GADT + row * L + offs, mask=m, other=0.0)
        else:
            gadt = tl.zeros([BL], dtype=tl.float32)
        # separate roundings (no FMA contraction): the same bits as autograd's mul then accumulate
        gdts = libdevice.mul_rn(gadt, tl.where(na > a_max, a_max, na))
        if HAS_GDTO:
            gdts = libdevice.add_rn(tl.load(GDTO + row * L + offs, mask=m, other=0.0), gdts)
        # ADT = clamp(-softplus(a)) * dts
        g_na = tl.where(na <= a_max, libdevice.mul_rn(gadt, dts), 0.0)  # clamp backward: pass where input <= max
        da = _softplus_bwd(-g_na, a)
        dx = _softplus_bwd(gdts, x)
        tl.store(DA + row * L + offs, da.to(DA.dtype.element_ty), mask=m)
        tl.store(DDT + row * L + offs, dx.to(DDT.dtype.element_ty), mask=m)
        tl.store(DBIAS_PART + blk * tl.num_programs(0) + row, tl.sum(tl.where(m, dx, 0.0), axis=0))

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

_BL = 1024


class _FusedADT(torch.autograd.Function):
    @staticmethod
    def forward(ctx, A, dt, dt_bias, a_max: float):
        Bsz, H, L = A.shape
        A, dt = A.contiguous(), dt.contiguous()
        adt = torch.empty((Bsz, H, L), dtype=torch.float32, device=A.device)
        dts = torch.empty_like(adt)
        grid = (Bsz * H, triton.cdiv(L, _BL))
        _adt_fwd_kernel[grid](A, dt, dt_bias, adt, dts, H, L, a_max, BL=_BL)
        ctx.save_for_backward(A, dt, dt_bias)
        ctx.a_max = a_max
        return adt, dts

    @staticmethod
    def backward(ctx, gadt, gdts):
        A, dt, dt_bias = ctx.saved_tensors
        Bsz, H, L = A.shape
        nb = triton.cdiv(L, _BL)
        da = torch.empty_like(A)
        ddt = torch.empty_like(dt)
        part = torch.empty((nb, Bsz * H), dtype=torch.float32, device=A.device)
        gadt = gadt.contiguous() if gadt is not None else None
        gdts = gdts.contiguous() if gdts is not None else None
        _adt_bwd_kernel[(Bsz * H, nb)](
            A, dt, dt_bias, gadt if gadt is not None else A, gdts if gdts is not None else A, da, ddt, part, H, L,
            ctx.a_max, HAS_GADT=gadt is not None, HAS_GDTO=gdts is not None, BL=_BL)
        dbias = part.view(nb * Bsz, H).sum(0).to(dt_bias.dtype)
        return da, ddt, dbias, None


def fused_adt(A: torch.Tensor, dt: torch.Tensor, dt_bias: torch.Tensor, A_floor: float):
    """(ADT, DT) fp32 [B, H, L] from A, dt [B, H, L] and dt_bias [H]; see the module docstring."""
    return _FusedADT.apply(A, dt, dt_bias, -float(A_floor))


def eager_adt(A, dt, dt_bias, A_floor):
    """The eager reference (dragon_mamba3.py)."""
    dt = dt.to(torch.float32)
    _A = -torch.nn.functional.softplus(A.to(torch.float32))
    _A = torch.clamp(_A, max=-A_floor)
    dt = torch.nn.functional.softplus(dt + dt_bias[:, None])
    return _A * dt, dt


class _ParamsToF32(torch.autograd.Function):
    """[p.float() for p in params] with one cat + cast kernel pair in each direction instead of one cast per
    parameter (bitwise the same: the casts are elementwise)."""

    @staticmethod
    def forward(ctx, *params):
        ctx.meta = [(p.shape, p.numel(), p.dtype) for p in params]
        flat = torch.cat([p.reshape(-1) for p in params]).float()
        return tuple(t.view(shape) for t, (shape, _, _) in zip(flat.split([n for _, n, _ in ctx.meta]), ctx.meta))

    @staticmethod
    def backward(ctx, *grads):
        dtype = ctx.meta[0][2]
        flat = torch.cat([
            (g if g is not None else torch.zeros(shape, dtype=torch.float32, device=grads[0].device)).reshape(-1)
            for g, (shape, _, _) in zip(grads, ctx.meta)]).to(dtype)
        return tuple(t.view(shape) for t, (shape, _, _) in zip(flat.split([n for _, n, _ in ctx.meta]), ctx.meta))


def params_to_f32(*params):
    """fp32 copies of same-dtype parameters (grouped casts); plain .float() when already fp32 or mixed dtypes."""
    if not FUSED_ADT or any(p.dtype != params[0].dtype for p in params) or params[0].dtype == torch.float32:
        return tuple(p.to(torch.float32) for p in params)
    return _ParamsToF32.apply(*params)
