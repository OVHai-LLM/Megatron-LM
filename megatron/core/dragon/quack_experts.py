"""Dragon routed experts on Quack varlen-M grouped GEMMs (SonicMoE-style), on by default (DRAGON_QUACK_EXPERTS=0: TE path).

Replaces the TE grouped-tensor path of TEGroupedMLP for Dragon's experts (squared ReLU weighted by the router
probabilities, no bias, no GLU, bf16, TP 1). Same parameters (linear_fc1.weight{i} [F, K], linear_fc2.weight{i}
[K, F]) and checkpoints; only the kernels change:

  forward   pre, a = relu(x W1_e^T)^2         one varlen-M GEMM, activation in the epilogue (fp32 accumulator)
            y      = p * (a W2_e^T)           one varlen-M GEMM + a row scale on the [M, K] output
  backward  dpre, h, dp = dact GEMM:  dout = dy W2_e, dpre = relu_sq'(pre) * p * dout, h = a * p,
                                      dp = sum(dout * a)   (all in the epilogue of one GEMM)
            dW2_e = dy_e^T h_e, dW1_e = dpre_e^T x_e   two varlen-K GEMMs, accumulated into main_grad
            dx    = dpre W1_e                           one varlen-M GEMM

No padding of the expert segments (the TE path pads every expert to 256 tokens: copies in both directions and a
tokens_per_expert.tolist() host sync), no separate activation / probability kernels, no per-expert weight-gradient
GEMMs. Token counts stay on the device (cu_seqlens from a cumsum).

Weights are stacked per call (one copy kernel per matrix, ~20 us), not saved for the backward.
"""

import os
from typing import List

import torch

QUACK_EXPERTS = os.environ.get("DRAGON_QUACK_EXPERTS", "1") == "1"
# Quack's autotuner keys on the exact tensor shapes: the routed token count changes every microbatch, so tuned
# calls would re-tune (and compile dozens of configs) on every call. Use the heuristic configs.
TUNED = False

_DUMMY = {}

try:
    import triton
    import triton.language as tl

    @triton.jit
    def _row_scale_kernel(Y, P, stride_y, N, BLOCK_N: tl.constexpr):
        """Y[r, :] = bf16(fp32(Y[r, :]) * fp32(P[r])) in place."""
        r = tl.program_id(0).to(tl.int64)
        p = tl.load(P + r).to(tl.float32)
        for off in range(0, N, BLOCK_N):
            cols = off + tl.arange(0, BLOCK_N)
            mask = cols < N
            y = tl.load(Y + r * stride_y + cols, mask=mask).to(tl.float32)
            tl.store(Y + r * stride_y + cols, (y * p).to(Y.dtype.element_ty), mask=mask)

    @triton.jit
    def _small_wgrad_kernel(A, B, C, CU, KD, N, s_ak, s_am, s_bm, s_bn, s_ce, s_ck, s_cn,
                            BK: tl.constexpr, BN: tl.constexpr, BT: tl.constexpr):
        """C[e] += A[:, seg_e] @ B[seg_e, :] in fp32 (seg_e = CU[e]:CU[e+1]); one program per (C tile, expert)."""
        e = tl.program_id(1)
        n_tiles_n = tl.cdiv(N, BN)
        rk = (tl.program_id(0) // n_tiles_n) * BK + tl.arange(0, BK)
        rn = (tl.program_id(0) % n_tiles_n) * BN + tl.arange(0, BN)
        t0 = tl.load(CU + e)
        t1 = tl.load(CU + e + 1)
        if t1 > t0:
            acc = tl.zeros((BK, BN), dtype=tl.float32)
            for t in range(t0, t1, BT):
                rt = t + tl.arange(0, BT)
                a = tl.load(A + rk[:, None] * s_ak + rt[None, :].to(tl.int64) * s_am,
                            mask=(rk[:, None] < KD) & (rt[None, :] < t1), other=0.0)
                b = tl.load(B + rt[:, None].to(tl.int64) * s_bm + rn[None, :] * s_bn,
                            mask=(rt[:, None] < t1) & (rn[None, :] < N), other=0.0)
                acc = tl.dot(a, b, acc)
            cp = C + e.to(tl.int64) * s_ce + rk[:, None] * s_ck + rn[None, :] * s_cn
            m = (rk[:, None] < KD) & (rn[None, :] < N)
            tl.store(cp, tl.load(cp, mask=m) + acc, mask=m)

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False

# Quack's varlen-K GEMM (the expert weight gradients) intermittently hits an illegal address when only a few
# tokens are routed to the rank (1-129 tokens seen, e.g. 1 token on 1 of 64 experts; never with >= 1000), depending
# on the memory layout and the preceding calls. Below SMALL_WGRAD_M routed tokens the weight gradients use the
# small Triton kernel above instead (fp32 accumulation into the same buffers, cu_seqlens read on the device).
SMALL_WGRAD_M = int(os.environ.get("DRAGON_QUACK_SMALL_WGRAD_M", "1024"))


def _small_wgrad_(out: torch.Tensor, A: torch.Tensor, B: torch.Tensor, cu: torch.Tensor):
    """out[e] (fp32 [E, KD, N]) += A[:, seg_e] @ B[seg_e, :] for A [KD, M], B [M, N] (any strides)."""
    E, KD, N = out.shape
    BK, BN, BT = 64, 64, 32
    grid = (triton.cdiv(KD, BK) * triton.cdiv(N, BN), E)
    _small_wgrad_kernel[grid](A, B, out, cu, KD, N, A.stride(0), A.stride(1), B.stride(0), B.stride(1),
                              out.stride(0), out.stride(1), out.stride(2), BK=BK, BN=BN, BT=BT, num_warps=4)
    return out


def _scale_rows_(y: torch.Tensor, probs: torch.Tensor) -> torch.Tensor:
    """y * probs[:, None] computed in fp32 and rounded once (the same bits as
    (y.float() * probs.float()[:, None]).to(y.dtype)), in place, one kernel instead of three."""
    if not HAVE_TRITON or y.stride(-1) != 1 or y.shape[0] == 0:
        return (y.float() * probs.float().unsqueeze(-1)).to(y.dtype)
    N = y.shape[-1]
    _row_scale_kernel[(y.shape[0],)](y, probs.contiguous(), y.stride(0), N,
                                     BLOCK_N=min(triton.next_power_of_2(N), 1024))
    return y
_WARNED = False


def _dummy_grad(p: torch.Tensor) -> torch.Tensor:
    """Placeholder param.grad when the gradient already went to main_grad (as TE's fuse_wgrad_accumulation)."""
    key = (tuple(p.shape), p.dtype, p.device)
    t = _DUMMY.get(key)
    if t is None:
        t = _DUMMY[key] = torch.zeros(p.shape, dtype=p.dtype, device=p.device)
    return t


def _stack(ws: List[torch.Tensor]) -> torch.Tensor:
    return torch.stack(ws, dim=0)


def _contiguous_view(ts: List[torch.Tensor]):
    """[E, *shape] view over tensors laid out back to back in memory (in order), else None."""
    t0 = ts[0]
    n = t0.numel()
    if not t0.is_contiguous():
        return None
    base = t0.data_ptr()
    es = t0.element_size()
    for i, t in enumerate(ts):
        if not t.is_contiguous() or t.dtype != t0.dtype or t.shape != t0.shape or t.data_ptr() != base + i * n * es:
            return None
    return torch.as_strided(t0, (len(ts),) + tuple(t0.shape), (n,) + tuple(t0.stride()))


def _accumulate_wgrad(params: List[torch.Tensor], grad: torch.Tensor, A: torch.Tensor, B: torch.Tensor, cu):
    """grad_e = A_e^T B_e over the varlen-K segments, added into each param's main_grad when the DDP
    gradient-accumulation fusion is on (returns dummy grads), else returned as per-param grads."""
    from quack.gemm_interface import gemm, gemm_add_inplace

    small = HAVE_TRITON and A.shape[-1] < SMALL_WGRAD_M
    shape = (len(params), A.shape[0], B.shape[1])

    def fresh():
        if small:
            return _small_wgrad_(torch.zeros(shape, dtype=torch.float32, device=A.device), A, B, cu)
        return gemm(A, B, cu_seqlens_k=cu, out_dtype=torch.float32, tuned=TUNED)

    if all(hasattr(p, "main_grad") and p.main_grad is not None for p in params):
        view = _contiguous_view([p.main_grad for p in params])
        if view is not None and small and view.dtype == torch.float32:
            _small_wgrad_(view, A, B, cu)
        elif view is not None and not small:
            gemm_add_inplace(A, B, view, cu_seqlens_k=cu, tuned=TUNED)
        else:
            torch._foreach_add_([p.main_grad for p in params], list(fresh().unbind(0)))
        for p in params:
            p.grad_added_to_main_grad = True
        return [_dummy_grad(p) for p in params]
    return [gi.to(p.dtype) for gi, p in zip(fresh().unbind(0), params)]


def _grouped_view(p: torch.Tensor, E: int) -> torch.Tensor:
    """[E, out, in] plain-tensor view of a TE single grouped weight (GroupedTensor parameter)."""
    data = p.rowwise_data
    return data.view(E, -1, p.shape[-1])


def _accumulate_wgrad_grouped(p: torch.Tensor, A: torch.Tensor, B: torch.Tensor, cu, E: int):
    """Weight gradient of a single grouped weight: one varlen-K GEMM into its main_grad."""
    from quack.gemm_interface import gemm, gemm_add_inplace

    small = HAVE_TRITON and A.shape[-1] < SMALL_WGRAD_M
    if getattr(p, "main_grad", None) is not None:
        mg = p.main_grad.view(E, -1, p.shape[-1])
        if small and mg.dtype == torch.float32:
            _small_wgrad_(mg, A, B, cu)
        elif small:
            mg.add_(_small_wgrad_(torch.zeros(mg.shape, dtype=torch.float32, device=A.device), A, B, cu))
        else:
            gemm_add_inplace(A, B, mg, cu_seqlens_k=cu, tuned=TUNED)
        p.grad_added_to_main_grad = True
        return _dummy_grad(p)
    if small:
        g = _small_wgrad_(torch.zeros((E, A.shape[0], B.shape[1]), dtype=torch.float32, device=A.device), A, B, cu)
    else:
        g = gemm(A, B, cu_seqlens_k=cu, out_dtype=torch.float32, tuned=TUNED)
    return g.to(p.dtype).view(p.shape)


class QuackGroupedExpertsFunction(torch.autograd.Function):
    """QuackExpertsFunction for single grouped weights (--moe-single-grouped-weight): no per-call weight stacks,
    one main_grad per matrix."""

    @staticmethod
    def forward(ctx, x, probs, cu, E: int, w1, w2):
        from quack.gemm_interface import gemm, gemm_act

        W1, W2 = _grouped_view(w1, E), _grouped_view(w2, E)  # [E, F, K], [E, K, F]
        pre, a = gemm_act(x, W1.mT, activation="relu_sq", cu_seqlens_m=cu, store_preact=True, tuned=TUNED)
        yu = gemm(a, W2.mT, cu_seqlens_m=cu, tuned=TUNED)
        y = _scale_rows_(yu, probs)
        ctx.save_for_backward(x, probs, cu, pre)
        ctx.w, ctx.E = (w1, w2), E
        return y

    @staticmethod
    def backward(ctx, dy):
        from quack.gemm_interface import gemm, gemm_dact

        x, probs, cu, pre = ctx.saved_tensors
        (w1, w2), E = ctx.w, ctx.E
        dy = dy.contiguous()
        W1, W2 = _grouped_view(w1, E), _grouped_view(w2, E)
        p32 = probs.float().contiguous()
        dpre, h, dp = gemm_dact(dy, W2, pre, activation="relu_sq", colvec_scale=p32, colvec_reduce=True,
                                cu_seqlens_m=cu, tuned=TUNED)
        g2 = _accumulate_wgrad_grouped(w2, dy.mT, h, cu, E)
        g1 = _accumulate_wgrad_grouped(w1, dpre.mT, x, cu, E)
        dx = gemm(dpre, W1, cu_seqlens_m=cu, tuned=TUNED)
        ctx.w = None
        return (dx, dp.to(probs.dtype), None, None, g1, g2)


class QuackExpertsFunction(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, probs, cu, n_fc1: int, *weights):
        from quack.gemm_interface import gemm, gemm_act

        w1s, w2s = list(weights[:n_fc1]), list(weights[n_fc1:])
        W1 = _stack(w1s)  # [E, F, K]
        W2 = _stack(w2s)  # [E, K, F]
        pre, a = gemm_act(x, W1.mT, activation="relu_sq", cu_seqlens_m=cu, store_preact=True, tuned=TUNED)
        yu = gemm(a, W2.mT, cu_seqlens_m=cu, tuned=TUNED)  # [M, K]
        y = _scale_rows_(yu, probs)
        ctx.save_for_backward(x, probs, cu, pre)
        ctx.w1s, ctx.w2s = w1s, w2s
        return y

    @staticmethod
    def backward(ctx, dy):
        from quack.gemm_interface import gemm, gemm_dact

        x, probs, cu, pre = ctx.saved_tensors
        w1s, w2s = ctx.w1s, ctx.w2s
        dy = dy.contiguous()
        W1 = _stack(w1s)  # [E, F, K]
        W2 = _stack(w2s)  # [E, K, F]
        p32 = probs.float().contiguous()
        dpre, h, dp = gemm_dact(dy, W2, pre, activation="relu_sq", colvec_scale=p32, colvec_reduce=True,
                                cu_seqlens_m=cu, tuned=TUNED)
        g2 = _accumulate_wgrad(w2s, None, dy.mT, h, cu)    # dW2_e [K, F] = dy_e^T h_e
        g1 = _accumulate_wgrad(w1s, None, dpre.mT, x, cu)  # dW1_e [F, K] = dpre_e^T x_e
        dx = gemm(dpre, W1, cu_seqlens_m=cu, tuned=TUNED)  # [M, K]
        ctx.w1s = ctx.w2s = None
        return (dx, dp.to(probs.dtype), None, None, *g1, *g2)


def cu_seqlens_from_counts(tokens_per_expert, num_experts: int, device) -> torch.Tensor:
    if not isinstance(tokens_per_expert, torch.Tensor):
        tokens_per_expert = torch.tensor(tokens_per_expert, dtype=torch.int64, device="cpu").to(
            device, non_blocking=True)
    cu = torch.zeros(num_experts + 1, dtype=torch.int32, device=device)
    torch.cumsum(tokens_per_expert.to(device), 0, out=cu[1:])
    return cu


def quack_experts_supported(mlp) -> str:
    """'' if TEGroupedMLP `mlp` can run on the Quack path, else the reason."""
    from megatron.core.activations import squared_relu

    try:
        import quack.gemm_interface  # noqa: F401
    except ImportError:
        return "quack not installed"
    c = mlp.config
    if c.fp8 or c.fp4:
        return "fp8/fp4"
    if mlp.tp_group.size() > 1:
        return "expert TP"
    if c.gated_linear_unit or c.activation_func != squared_relu or not c.use_fused_weighted_squared_relu:
        return "activation is not the weighted squared ReLU"
    if c.activation_func_tanh_clamp_scale is not None:
        return "tanh clamp"
    if c.add_bias_linear or c.moe_apply_probs_on_input:
        return "bias / probs on input"
    if getattr(c, "use_uscaling", False):
        return "u-muP fc2 alpha"
    if mlp.offload_expert_fc1 or mlp.offload_moe_act or mlp.offload_fused_group_mlp or mlp.activation_recompute:
        return "offloading / moe_act recompute"
    if getattr(mlp.linear_fc1, "delay_wgrad_compute", False):
        return "delayed wgrad"
    if getattr(mlp.linear_fc1, "single_grouped_weight", False):
        if not all(hasattr(m.weight, "rowwise_data") and m.weight.quantizer is None
                   for m in (mlp.linear_fc1, mlp.linear_fc2)):
            return "quantized single grouped weight"
    elif not hasattr(mlp.linear_fc1, "weight0"):
        return "no per-expert weights"
    return ""


def _run_forward_pre_hooks(module):
    """The DDP param all-gather pre-hooks of the bypassed TE modules (--overlap-param-gather)."""
    for hook in module._forward_pre_hooks.values():
        hook(module, ())


def quack_experts_forward(mlp, hidden, tokens_per_expert, probs):
    fc1, fc2 = mlp.linear_fc1, mlp.linear_fc2
    _run_forward_pre_hooks(fc1)
    _run_forward_pre_hooks(fc2)
    E = mlp.num_local_experts
    shape = hidden.shape
    x = hidden.reshape(-1, shape[-1])
    if not x.is_contiguous():
        x = x.contiguous()
    cu = getattr(tokens_per_expert, "_dragon_cu_seqlens", None)  # from the index chunk sort (one kernel)
    if cu is None or cu.numel() != E + 1:
        cu = cu_seqlens_from_counts(tokens_per_expert, E, x.device)
    if getattr(fc1, "single_grouped_weight", False):
        y = QuackGroupedExpertsFunction.apply(x, probs.reshape(-1), cu, E, fc1.weight, fc2.weight)
    else:
        w1s = [getattr(fc1, f"weight{i}") for i in range(E)]
        w2s = [getattr(fc2, f"weight{i}") for i in range(E)]
        y = QuackExpertsFunction.apply(x, probs.reshape(-1), cu, E, *w1s, *w2s)
    return y.view(*shape[:-1], y.shape[-1])
