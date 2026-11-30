# FlashAttention 4 (flash_attn.cute) core attention for Megatron, a drop-in for TEDotProductAttention
# in the Dragon layer specs. Installed into code/megatron/megatron/core/extensions/ by setup-mg-fa4.sh.
#
# Same constructor and forward as TEDotProductAttention, for what Dragon uses:
#   sbhd (S, B, H, D) or thd (T, H, D) with packed_seq_params (cu_seqlens[_padded], max_seqlen),
#   GQA, causal / padding_causal / no_mask / padding, sliding window (left, 0), softcap,
#   softmax_scale (default 1/sqrt(D)), concat_heads.
# Not supported (asserted): context parallelism, attention bias, attention dropout, non-vanilla softmax.
import math
from typing import Optional, Tuple

import torch
from torch import Tensor

from megatron.core.packed_seq_params import PackedSeqParams
from megatron.core.transformer.enums import AttnMaskType
from megatron.core.transformer.module import MegatronModule

from flash_attn.cute import flash_attn_func, flash_attn_varlen_func

_CAUSAL = (AttnMaskType.causal, AttnMaskType.padding_causal, AttnMaskType.causal_bottom_right)
_NON_CAUSAL = (AttnMaskType.no_mask, AttnMaskType.padding)


def _valid_rows(cu: Tensor, cu_pad: Tensor, total: int) -> Tensor:
    """(total, 1, 1) bool: row t holds a real token (not padding) of the packed thd batch."""
    pos = torch.arange(total, device=cu.device)
    nseq = cu.numel() - 1
    seq = torch.searchsorted(cu_pad[1:].long(), pos, right=True)  # sequence of each row
    s = seq.clamp_max(nseq - 1)
    valid = (seq < nseq) & (pos - cu_pad[:-1].long()[s] < (cu[1:] - cu[:-1]).long()[s])
    return valid[:, None, None]


class FA4DotProductAttention(MegatronModule):
    """Core attention through FlashAttention 4 (CuTe DSL; sm90 / sm100 / sm103)."""

    def __init__(
        self,
        config,
        layer_number: int,
        attn_mask_type: AttnMaskType,
        attention_type: str,
        attention_dropout: Optional[float] = None,
        softmax_scale: Optional[float] = None,
        num_attention_heads: Optional[int] = None,
        num_query_groups: Optional[int] = None,
        k_channels: Optional[int] = None,
        v_channels: Optional[int] = None,
        softcap: Optional[float] = None,
        cp_comm_type: str = "p2p",
        pg_collection=None,
    ):
        super().__init__(config=config)
        assert config.context_parallel_size == 1, "FA4DotProductAttention: no context parallelism"
        dropout = config.attention_dropout if attention_dropout is None else attention_dropout
        assert dropout == 0.0, f"FA4DotProductAttention: no attention dropout (got {dropout})"
        assert getattr(config, "softmax_type", "vanilla") == "vanilla", "FA4: vanilla softmax only"
        assert attention_type == "self", f"FA4DotProductAttention: self attention only ({attention_type})"
        self.layer_number = layer_number
        self.attn_mask_type = attn_mask_type
        self.softmax_scale = softmax_scale
        self.softcap = float(getattr(config, "softcap_attn", 0.0) if softcap is None else softcap or 0.0)
        self.default_window = getattr(config, "window_size", None)
        self.deterministic = bool(getattr(config, "deterministic_mode", False))

    @staticmethod
    def _window(window_size: Optional[Tuple[int, int]]):
        if window_size is None:
            return (None, None)
        left, right = window_size
        return (None if left is None or left < 0 else int(left),
                None if right is None or right < 0 else int(right))

    def forward(
        self,
        query: Tensor,
        key: Tensor,
        value: Tensor,
        attention_mask: Optional[Tensor],
        attn_mask_type: Optional[AttnMaskType] = None,
        attention_bias: Optional[Tensor] = None,
        window_size: Optional[Tuple[int, int]] = None,
        concat_heads: bool = True,
        packed_seq_params: Optional[PackedSeqParams] = None,
    ):
        assert attention_bias is None, "FA4DotProductAttention: no attention bias"
        mask_type = self.attn_mask_type if attn_mask_type is None else attn_mask_type
        assert mask_type in _CAUSAL + _NON_CAUSAL, f"FA4DotProductAttention: mask {mask_type}"
        causal = mask_type in _CAUSAL
        window = self._window(window_size if window_size is not None else self.default_window)
        scale = self.softmax_scale if self.softmax_scale is not None else 1.0 / math.sqrt(query.size(-1))
        kw = dict(softmax_scale=scale, causal=causal, window_size=window, softcap=self.softcap,
                  deterministic=self.deterministic)
        dtype = query.dtype

        thd = packed_seq_params is not None and packed_seq_params.qkv_format == "thd"
        if thd:
            query, key, value = (x if x.stride(-1) == 1 else x.contiguous() for x in (query, key, value))
            p = packed_seq_params
            cu_q, cu_k = p.cu_seqlens_q, p.cu_seqlens_kv
            cu_q_pad = getattr(p, "cu_seqlens_q_padded", None)
            cu_k_pad = getattr(p, "cu_seqlens_kv_padded", None)
            padded = (cu_q_pad is not None and cu_q_pad is not cu_q) or (
                cu_k_pad is not None and cu_k_pad is not cu_k)
            if padded:
                # sequences start at the padded offsets and use only their real lengths. FA4 leaves
                # the padding rows of out (forward) and of dq/dk/dv (backward) unwritten, so the
                # inputs and the output go through torch.where: padding rows get exact zeros, both
                # ways (as with TE), and garbage there never reaches the model.
                cu_q_pad = cu_q if cu_q_pad is None else cu_q_pad
                cu_k_pad = cu_k if cu_k_pad is None else cu_k_pad
                vq = _valid_rows(cu_q, cu_q_pad, query.size(0))
                vk = vq if cu_k_pad is cu_q_pad and cu_k is cu_q else _valid_rows(cu_k, cu_k_pad, key.size(0))
                zero = query.new_zeros(())
                query = torch.where(vq, query, zero)
                key, value = torch.where(vk, key, zero), torch.where(vk, value, zero)
                out, _ = flash_attn_varlen_func(
                    query, key, value,
                    cu_seqlens_q=cu_q_pad.int(), cu_seqlens_k=cu_k_pad.int(),
                    seqused_q=(cu_q[1:] - cu_q[:-1]).int(), seqused_k=(cu_k[1:] - cu_k[:-1]).int(),
                    max_seqlen_q=p.max_seqlen_q, max_seqlen_k=p.max_seqlen_kv, **kw)
                out = torch.where(vq, out, zero)
            else:
                out, _ = flash_attn_varlen_func(
                    query, key, value, cu_seqlens_q=cu_q.int(), cu_seqlens_k=cu_k.int(),
                    max_seqlen_q=p.max_seqlen_q, max_seqlen_k=p.max_seqlen_kv, **kw)
            out = out.to(dtype)  # (T, H, D)
            return out.reshape(out.size(0), -1) if concat_heads else out

        # sbhd -> bshd for FA4, back to sbhd
        assert query.dim() == 4, f"FA4DotProductAttention: expected sbhd, got {tuple(query.shape)}"
        q, k, v = (x.transpose(0, 1).contiguous() for x in (query, key, value))
        out, _ = flash_attn_func(q, k, v, **kw)
        out = out.to(dtype).transpose(0, 1)  # (S, B, H, D)
        if concat_heads:
            return out.reshape(out.size(0), out.size(1), -1)
        return out.contiguous()

    def sharded_state_dict(self, prefix: str = "", sharded_offsets=(), metadata=None):
        return {}
