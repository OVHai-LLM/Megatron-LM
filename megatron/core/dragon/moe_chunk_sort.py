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


def chunk_sort_index(split_sizes: torch.Tensor, sorted_idxs: torch.Tensor, total: int):
    """Row permutation of sort_chunks_by_idxs: the input is split in chunks of `split_sizes` (device tensor),
    the output concatenates the chunks in the order `sorted_idxs`. Returns (idx, inv) with out = in[idx],
    in = out[inv]. `total` = sum(split_sizes), known on the host (no sync)."""
    dev = split_sizes.device
    sizes = split_sizes.to(torch.int64)
    sorted_idxs = sorted_idxs.to(device=dev, dtype=torch.int64)
    in_start = torch.cumsum(sizes, 0) - sizes
    sizes_out = sizes.index_select(0, sorted_idxs)
    out_start = torch.cumsum(sizes_out, 0) - sizes_out
    n = sizes_out.numel()
    chunk = torch.repeat_interleave(torch.arange(n, device=dev), sizes_out, output_size=total)
    pos = torch.arange(total, device=dev)
    idx = (in_start.index_select(0, sorted_idxs) - out_start).index_select(0, chunk) + pos
    inv = torch.empty_like(idx)
    inv.index_copy_(0, idx, pos)
    return idx, inv
