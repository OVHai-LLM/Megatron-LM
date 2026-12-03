"""Thin TE linear for plain bf16 layers without tensor parallelism (DRAGON_FAST_LINEAR=1, default).

TELinear's forward goes through TE's module machinery on every call (quantizer / fp8 / userbuffers / offloading /
debug checks, workspaces, the _Linear autograd function's argument packing): on GB300 the host time per call exceeds
the GEMM time of Dragon's small projections, and the GPU idles before each of them (~220 ms per 32k step). This path
runs the same cuBLASLt GEMMs through transformer_engine's general_gemm (the calls TE's _Linear makes for bf16:
fprop "TN", dgrad "NN", wgrad "NT" accumulated in fp32 into main_grad), so the results are bitwise the same, with
none of the per-call module logic. Used only when nothing fancy is on: no fp8 / fp4, TP 1, no userbuffers, no
delayed wgrad, no CPU offloading (the per-module GEMM alphas alpha_fwd / alpha_bwd of the OVHai TE fork are honoured); otherwise TELinear's own forward runs.
"""

import os

import torch

FAST_LINEAR = os.environ.get("DRAGON_FAST_LINEAR", "1") == "1"
# backward GEMMs: "te" (default: general_gemm, bitwise the same as TE's _Linear) or "quack" (dgrad gemm, wgrad
# gemm_add_inplace into the fp32 main_grad; same results to ~1e-5 but ~2.4% slower per 32k step on GB300: cuBLAS's
# nvjet kernels beat Quack's untuned ones on these shapes)
BWD = os.environ.get("DRAGON_FAST_LINEAR_BWD", "te")
TUNED = os.environ.get("DRAGON_FAST_LINEAR_TUNED", "0") == "1"  # Quack autotuning (fixed shapes: tunes once each)

_DUMMY = {}


def _dummy_wgrad(w: torch.Tensor) -> torch.Tensor:
    key = (tuple(w.shape), w.dtype, w.device)
    t = _DUMMY.get(key)
    if t is None:
        t = _DUMMY[key] = torch.zeros(w.shape, dtype=w.dtype, device=w.device)
    return t


class _FastLinear(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, weight, bias, fuse_wgrad: bool, alpha_fwd: float, alpha_bwd: float):
        from transformer_engine.pytorch.cpp_extensions import general_gemm

        shape = x.shape
        x2 = x.reshape(-1, shape[-1])
        if not x2.is_contiguous():
            x2 = x2.contiguous()
        out, *_ = general_gemm(weight, x2, out_dtype=x.dtype, alpha=alpha_fwd, bias=bias)
        ctx.save_for_backward(x2, weight, bias)
        ctx.shape, ctx.has_bias, ctx.fuse_wgrad, ctx.alpha_bwd = shape, bias is not None, fuse_wgrad, alpha_bwd
        return out.view(*shape[:-1], out.shape[-1])

    @staticmethod
    def backward(ctx, dy):
        if BWD == "quack":
            return _quack_backward(ctx, dy)
        from transformer_engine.pytorch.cpp_extensions import general_gemm

        x2, weight, bias = ctx.saved_tensors
        a = ctx.alpha_bwd
        dy2 = dy.reshape(-1, dy.shape[-1])
        if not dy2.is_contiguous():
            dy2 = dy2.contiguous()
        dx = None
        if ctx.needs_input_grad[0]:
            dx, *_ = general_gemm(weight, dy2, out_dtype=dy.dtype, layout="NN", alpha=a,
                                  use_split_accumulator=True, grad=True)
            dx = dx.view(ctx.shape)
        dw = db = None
        if ctx.needs_input_grad[1]:
            # like TE's _Linear (bf16): the bias gradient comes out of the wgrad GEMM's epilogue
            if ctx.fuse_wgrad and getattr(weight, "main_grad", None) is not None:
                _, db, *_ = general_gemm(x2, dy2, out_dtype=weight.main_grad.dtype, accumulate=True, layout="NT",
                                         out=weight.main_grad, alpha=a, bias=bias, use_split_accumulator=True,
                                         grad=True)
                if hasattr(weight, "grad_added_to_main_grad"):
                    weight.grad_added_to_main_grad = True
                    dw = _dummy_wgrad(weight)
                else:
                    dw = None
            else:
                dw, db, *_ = general_gemm(x2, dy2, out_dtype=weight.dtype, layout="NT", alpha=a, bias=bias,
                                          use_split_accumulator=True, grad=True)
        if ctx.has_bias and ctx.needs_input_grad[2]:
            if db is None:
                db = dy2.sum(0)
        else:
            db = None
        return dx, dw, db, None, None, None


def _quack_backward(ctx, dy):
    from quack.gemm_interface import gemm, gemm_add_inplace

    x2, weight, _ = ctx.saved_tensors
    a = ctx.alpha_bwd
    dy2 = dy.reshape(-1, dy.shape[-1])
    if not dy2.is_contiguous():
        dy2 = dy2.contiguous()
    dx = dw = db = None
    if ctx.needs_input_grad[0]:
        dx = gemm(dy2, weight, alpha=a, tuned=TUNED).view(ctx.shape)  # [M, N] @ [N, K]
    if ctx.needs_input_grad[1]:
        if ctx.fuse_wgrad and getattr(weight, "main_grad", None) is not None:
            gemm_add_inplace(dy2.mT, x2, weight.main_grad, alpha=a, tuned=TUNED)  # main_grad [N, K] += dy^T x (fp32)
            if hasattr(weight, "grad_added_to_main_grad"):
                weight.grad_added_to_main_grad = True
                dw = _dummy_wgrad(weight)
        else:
            dw = gemm(dy2.mT, x2, out_dtype=weight.dtype, alpha=a, tuned=TUNED)
    if ctx.has_bias and ctx.needs_input_grad[2]:
        db = dy2.sum(0)
    return dx, dw, db, None, None, None


def fast_linear_ok(m, x: torch.Tensor) -> bool:
    """Whether TELinear `m` can run on the thin path for input `x` (decided per call: cheap attribute checks)."""
    if not FAST_LINEAR:
        return False
    ok = getattr(m, "_dragon_fast_linear_ok", None)
    if ok is None:
        c = m.config
        w = getattr(m, "weight", None)
        ok = (
            w is not None
            and type(w) in (torch.nn.Parameter, torch.Tensor)
            and w.dtype in (torch.bfloat16, torch.float16)
            and not c.fp8
            and not getattr(c, "fp4", None)
            and getattr(m, "tp_size", 1) == 1
            and not getattr(c, "tp_comm_overlap", False)
            and not getattr(c, "delay_wgrad_compute", False)
            and not getattr(c, "use_uscaling", False)
            and not getattr(c, "cpu_offloading", False)
            and not getattr(c, "fine_grained_activation_offloading", False)
            and not getattr(m, "te_quant_params", None)
            and not getattr(w, "overwrite_main_grad", False)
            and not getattr(m, "symmetric_ar_type", None)
        )
        m._dragon_fast_linear_ok = ok
    return ok and x.dtype == m.weight.dtype and x.is_cuda


def fast_linear_forward(m, x: torch.Tensor):
    """(out, bias) like TELinear.forward."""
    bias = getattr(m, "bias", None)
    if bias is not None and bias.numel() == 0:
        bias = None
    return_bias = getattr(m, "te_return_bias", False)
    out = _FastLinear.apply(x, m.weight, None if return_bias else bias,
                            bool(getattr(m, "fuse_wgrad_accumulation", False)),
                            float(getattr(m, "alpha_fwd", 1.0)), float(getattr(m, "alpha_bwd", 1.0)))
    return (out, bias) if return_bias else (out, None)
