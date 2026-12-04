"""Fused Mamba-3 B / C / angle prologue (DRAGON_M3_FUSED_BC=1, default).

Eager (megatron/core/dragon/dragon_mamba3.py), on the in_proj_dyn output BCangle [L, 1, 2 * R * N + S]:
    B, C, angle = split(BCangle)                       # 3 copies
    B = rearrange(B, "l b (G r n) -> l b r G n"); C = ...
    B = B_norm(B); C = C_norm(C)                       # 2 TE RMSNorm (op fuser) calls
    B = rearrange(B, "l b r G n -> b l r G n").contiguous(); C = ...   # 2 copies
    angle = angle.transpose(0, 1).float().contiguous().unsqueeze(-2)  # 1 cast
~8 kernels and a dozen Python-level calls per layer and microbatch, all launch-bound (the GPU waits on the host).
Here one Triton kernel forward and one backward (+ one reduction for the two norm weights' gradients). With one group
(G = 1, the only case the layer supports) the "(G r n) -> r G n" reorder is the identity in memory, so each of B and
C is L * R rows of N values normalized in place of the copy.

RMSNorm as TE computes it (fp32: rs = rsqrt(sum(x^2) / N + eps), y = (x * rs) * gamma with gamma = w (+ 1 if
zero-centered)); backward dx = rs * (dy * gamma - y_hat * mean(dy * gamma * y_hat)), dgamma = sum(dy * y_hat).
"""

import os

import torch

FUSED_BC = os.environ.get("DRAGON_M3_FUSED_BC", "1") == "1"

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _bc_fwd_kernel(X, WB, WC, BO, CO, AO, RSB, RSC, L, W, eps,
                       R: tl.constexpr, N: tl.constexpr, S: tl.constexpr, SP: tl.constexpr,
                       BT: tl.constexpr, ZC: tl.constexpr):
        pid = tl.program_id(0)
        t = pid * BT + tl.arange(0, BT)                    # tokens
        tm = t < L
        t64 = t.to(tl.int64)
        rows = (t64[:, None] * R + tl.arange(0, R)[None, :]).reshape(BT * R)   # (token, r) rows
        rm = (tm[:, None] & (tl.arange(0, R)[None, :] >= 0)).reshape(BT * R)
        n = tl.arange(0, N)
        src = (t64[:, None] * W + tl.arange(0, R)[None, :] * N).reshape(BT * R)
        wb = tl.load(WB + n).to(tl.float32)
        wc = tl.load(WC + n).to(tl.float32)
        if ZC:
            wb = wb + 1.0
            wc = wc + 1.0
        # B
        x = tl.load(X + src[:, None] + n[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        rs = tl.math.rsqrt(tl.sum(x * x, axis=1) * (1.0 / N) + eps)
        y = (x * rs[:, None]) * wb[None, :]
        tl.store(BO + rows[:, None] * N + n[None, :], y.to(BO.dtype.element_ty), mask=rm[:, None])
        tl.store(RSB + rows, rs, mask=rm)
        # C
        x = tl.load(X + src[:, None] + R * N + n[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        rs = tl.math.rsqrt(tl.sum(x * x, axis=1) * (1.0 / N) + eps)
        y = (x * rs[:, None]) * wc[None, :]
        tl.store(CO + rows[:, None] * N + n[None, :], y.to(CO.dtype.element_ty), mask=rm[:, None])
        tl.store(RSC + rows, rs, mask=rm)
        # angles -> fp32
        s = tl.arange(0, SP)
        am = tm[:, None] & (s[None, :] < S)
        a = tl.load(X + t64[:, None] * W + 2 * R * N + s[None, :], mask=am, other=0.0)
        tl.store(AO + t64[:, None] * S + s[None, :], a.to(tl.float32), mask=am)

    @triton.jit
    def _bc_bwd_kernel(X, WB, WC, DB, DC, DA, RSB, RSC, DX, DWP, L, W,
                       R: tl.constexpr, N: tl.constexpr, S: tl.constexpr, SP: tl.constexpr,
                       BT: tl.constexpr, ZC: tl.constexpr):
        pid = tl.program_id(0)
        t = pid * BT + tl.arange(0, BT)
        tm = t < L
        t64 = t.to(tl.int64)
        rows = (t64[:, None] * R + tl.arange(0, R)[None, :]).reshape(BT * R)
        rm = (tm[:, None] & (tl.arange(0, R)[None, :] >= 0)).reshape(BT * R)
        n = tl.arange(0, N)
        src = (t64[:, None] * W + tl.arange(0, R)[None, :] * N).reshape(BT * R)
        wb = tl.load(WB + n).to(tl.float32)
        wc = tl.load(WC + n).to(tl.float32)
        if ZC:
            wb = wb + 1.0
            wc = wc + 1.0
        # B
        x = tl.load(X + src[:, None] + n[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        rs = tl.load(RSB + rows, mask=rm, other=0.0)
        yh = x * rs[:, None]
        dy = tl.load(DB + rows[:, None] * N + n[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        dz = dy * wb[None, :]
        mdyy = tl.sum(dz * yh, axis=1) * (1.0 / N)
        dx = rs[:, None] * (dz - yh * mdyy[:, None])
        tl.store(DX + src[:, None] + n[None, :], dx.to(DX.dtype.element_ty), mask=rm[:, None])
        tl.store(DWP + pid * 2 * N + n, tl.sum(dy * yh, axis=0))
        # C
        x = tl.load(X + src[:, None] + R * N + n[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        rs = tl.load(RSC + rows, mask=rm, other=0.0)
        yh = x * rs[:, None]
        dy = tl.load(DC + rows[:, None] * N + n[None, :], mask=rm[:, None], other=0.0).to(tl.float32)
        dz = dy * wc[None, :]
        mdyy = tl.sum(dz * yh, axis=1) * (1.0 / N)
        dx = rs[:, None] * (dz - yh * mdyy[:, None])
        tl.store(DX + src[:, None] + R * N + n[None, :], dx.to(DX.dtype.element_ty), mask=rm[:, None])
        tl.store(DWP + pid * 2 * N + N + n, tl.sum(dy * yh, axis=0))
        # angles: fp32 grad -> input dtype
        s = tl.arange(0, SP)
        am = tm[:, None] & (s[None, :] < S)
        da = tl.load(DA + t64[:, None] * S + s[None, :], mask=am, other=0.0)
        tl.store(DX + t64[:, None] * W + 2 * R * N + s[None, :], da.to(DX.dtype.element_ty), mask=am)

    HAVE_TRITON = True
except ImportError:  # pragma: no cover
    HAVE_TRITON = False

_BT = int(os.environ.get("DRAGON_M3_BC_BT", "8"))


class _BCPrologue(torch.autograd.Function):
    @staticmethod
    def forward(ctx, X, wB, wC, R, N, S, eps, zc):
        L, Bsz, W = X.shape
        assert Bsz == 1 and W == 2 * R * N + S and X.is_contiguous()
        dev = X.device
        Bo = torch.empty((1, L, R, 1, N), dtype=X.dtype, device=dev)
        Co = torch.empty_like(Bo)
        # (1, L, 1, S) with the strides of the eager angle.transpose(0, 1).float().contiguous().unsqueeze(-2)
        Ao = torch.empty((L, 1, S), dtype=torch.float32, device=dev).transpose(0, 1).unsqueeze(-2)
        rsB = torch.empty((L * R,), dtype=torch.float32, device=dev)
        rsC = torch.empty_like(rsB)
        _bc_fwd_kernel[(triton.cdiv(L, _BT),)](X, wB, wC, Bo, Co, Ao, rsB, rsC, L, W, eps, R=R, N=N, S=S,
                                                SP=triton.next_power_of_2(S), BT=_BT, ZC=zc, num_warps=4)
        ctx.save_for_backward(X, wB, wC, rsB, rsC)
        ctx.dims = (R, N, S, zc)
        return Bo, Co, Ao

    @staticmethod
    def backward(ctx, dB, dC, dA):
        X, wB, wC, rsB, rsC = ctx.saved_tensors
        R, N, S, zc = ctx.dims
        L, _, W = X.shape
        dev = X.device
        dB = torch.zeros((1, L, R, 1, N), dtype=X.dtype, device=dev) if dB is None else dB.contiguous()
        dC = torch.zeros((1, L, R, 1, N), dtype=X.dtype, device=dev) if dC is None else dC.contiguous()
        dA = torch.zeros((L, S), dtype=torch.float32, device=dev) if dA is None else dA.reshape(L, S).contiguous()
        dX = torch.empty_like(X)
        nprog = triton.cdiv(L, _BT)
        dwp = torch.empty((nprog, 2, N), dtype=torch.float32, device=dev)
        _bc_bwd_kernel[(nprog,)](X, wB, wC, dB, dC, dA, rsB, rsC, dX, dwp, L, W, R=R, N=N, S=S,
                                 SP=triton.next_power_of_2(S), BT=_BT, ZC=zc, num_warps=4)
        dw = dwp.sum(0)
        return dX, dw[0].to(wB.dtype), dw[1].to(wC.dtype), None, None, None, None, None


def fused_bc_ok(X: torch.Tensor, R: int, N: int, S: int) -> bool:
    return (FUSED_BC and HAVE_TRITON and X.is_cuda and X.dim() == 3 and X.shape[1] == 1 and X.is_contiguous()
            and (N & (N - 1)) == 0 and (R & (R - 1)) == 0 and X.shape[-1] == 2 * R * N + S)


def fused_bc(X, wB, wC, R, N, S, eps, zero_centered):
    """(B, C [1, L, R, 1, N] normalized, angles [1, L, 1, S] fp32) from BCangle [L, 1, 2 R N + S]."""
    return _BCPrologue.apply(X, wB, wC, R, N, S, float(eps), bool(zero_centered))
