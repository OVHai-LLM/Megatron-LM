"""Index-based sort / unsort of the all-to-all dispatcher's token chunks (DRAGON_MOE_IDX_SORT=1, default).

After the all-to-all, the received tokens are laid out [source rank][local expert]; the experts need them
[local expert][source rank], and the combine needs them back. TE's fused sort_chunks_by_index rebuilds a row map on
every call (4 times per MoE layer and microbatch: sort, unsort and their backwards; ~0.1 ms each on GB300 with 256
chunks). Here the row permutation is built once per layer and microbatch with a few small kernels and applied as
row gathers in both directions (the backward of a permutation gather is the gather by the inverse permutation).
Pure data movement: bitwise the same results.
"""

import os

import torch

IDX_SORT = os.environ.get("DRAGON_MOE_IDX_SORT", "1") == "1"


class _PermuteRows(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, idx, inv):
        ctx.save_for_backward(inv)
        return x.index_select(0, idx)

    @staticmethod
    def backward(ctx, g):
        (inv,) = ctx.saved_tensors
        return g.index_select(0, inv), None, None


def permute_rows(x: torch.Tensor, idx: torch.Tensor, inv: torch.Tensor) -> torch.Tensor:
    """out[j] = x[idx[j]]; differentiable (grad = gather by inv)."""
    return _PermuteRows.apply(x, idx, inv)


try:
    import triton
    import triton.language as tl

    @triton.jit
    def _chunk_sort_index_kernel(SIZES, ORDER, IDX, INV, CU, n_chunks, chunks_per_group,
                                 NC: tl.constexpr, BT: tl.constexpr):
        """Program j = output chunk j (input chunk ORDER[j]): idx[out_start + t] = in_start + t and the inverse;
        CU[g] = start of output group g (groups of `chunks_per_group` consecutive output chunks), CU[-1] = total."""
        j = tl.program_id(0)
        k = tl.arange(0, NC)
        m = k < n_chunks
        sizes = tl.load(SIZES + k, mask=m, other=0).to(tl.int64)
        order = tl.load(ORDER + k, mask=m, other=0).to(tl.int64)
        sizes_out = tl.load(SIZES + order, mask=m, other=0).to(tl.int64)
        c = tl.load(ORDER + j).to(tl.int64)
        in_start = tl.sum(tl.where(k < c, sizes, 0))
        out_start = tl.sum(tl.where(k < j, sizes_out, 0))
        n = tl.sum(tl.where(k == j, sizes_out, 0))
        if j % chunks_per_group == 0:
            tl.store(CU + j // chunks_per_group, out_start.to(tl.int32))
        if j == 0:
            tl.store(CU + n_chunks // chunks_per_group, tl.sum(sizes).to(tl.int32))
        for t0 in range(0, n, BT):
            t = t0 + tl.arange(0, BT)
            mt = t < n
            tl.store(IDX + out_start + t, in_start + t, mask=mt)
            tl.store(INV + in_start + t, out_start + t, mask=mt)

    HAVE_TRITON = True
except ImportError:
    HAVE_TRITON = False


def chunk_sort_index(split_sizes: torch.Tensor, sorted_idxs: torch.Tensor, total: int, num_groups: int = 1):
    """Row permutation of sort_chunks_by_idxs: the input is split in chunks of `split_sizes` (device tensor),
    the output concatenates the chunks in the order `sorted_idxs`. Returns (idx, inv, cu) with out = in[idx],
    in = out[inv], and cu (int32, num_groups + 1) the starts of `num_groups` equal groups of consecutive output
    chunks (the local experts' segments) followed by the total. `total` = sum(split_sizes), known on the host
    (no sync). One kernel launch."""
    dev = split_sizes.device
    n = split_sizes.numel()
    assert n % num_groups == 0
    sorted_idxs = sorted_idxs.to(device=dev)
    if HAVE_TRITON and dev.type == "cuda":
        idx = torch.empty(total, dtype=torch.int64, device=dev)
        inv = torch.empty(total, dtype=torch.int64, device=dev)
        cu = torch.empty(num_groups + 1, dtype=torch.int32, device=dev)
        _chunk_sort_index_kernel[(n,)](split_sizes, sorted_idxs, idx, inv, cu, n, n // num_groups,
                                       NC=triton.next_power_of_2(n), BT=256)
        return idx, inv, cu
    sizes = split_sizes.to(torch.int64)
    sorted_idxs = sorted_idxs.to(torch.int64)
    in_start = torch.cumsum(sizes, 0) - sizes
    sizes_out = sizes.index_select(0, sorted_idxs)
    out_start = torch.cumsum(sizes_out, 0) - sizes_out
    chunk = torch.repeat_interleave(torch.arange(n, device=dev), sizes_out, output_size=total)
    pos = torch.arange(total, device=dev)
    idx = (in_start.index_select(0, sorted_idxs) - out_start).index_select(0, chunk) + pos
    inv = torch.empty_like(idx)
    inv.index_copy_(0, idx, pos)
    cu = torch.cat([out_start[:: n // num_groups], out_start.new_tensor([total])]).to(torch.int32)
    return idx, inv, cu
