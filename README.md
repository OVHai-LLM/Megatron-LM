<div align="center">

Megatron-LM and Megatron Core
=============================

<h4>GPU-optimized library for training transformer models at scale</h4>

[![Documentation](https://img.shields.io/badge/docs-latest-brightgreen.svg?style=flat)](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)
[![version](https://img.shields.io/badge/release-0.19.0-green)](https://github.com/NVIDIA/Megatron-LM/releases)
[![license](https://img.shields.io/badge/license-Apache-blue)](./LICENSE)

<div align="left">

## Dragon on GB300: fast training (with the Q16 Mamba-3 state)

This branch (`dragon-v0.20.1-gb300`) is the Dragon / Olala port to Megatron core v0.20.1, tuned on GB300
(4 GPUs per node, NVLink 72). It needs:

| Component | Version |
|---|---|
| Megatron | this branch |
| Mamba-3 kernels | `OVHai-LLM/mamba`, branch `sm100-gb300` (sm100 forward / backward, Split Sequence paths, Q16 state) |
| Transformer Engine | the OVHai TE fork 2.20 (`dragon-v2.20.2`) |
| FlashAttention | FA4 (`flash_attn.cute`), used by `--dragon-core-attention fa4` |

### Recommended settings (dragon-7A1B, 1 node = 4 GB300, 64k-token packed sequences)

| What | Setting | Why |
|---|---|---|
| Parallelism | `--tensor-model-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 --moe-token-dispatcher-type alltoall` | Best of the EP sweep at 1 node (EP = GPUs per node; scale EP with the nodes) |
| MoE kernels | `--moe-grouped-gemm --moe-permute-fusion --moe-router-fusion` | Fused routing / permutation |
| Shared expert | `--moe-shared-expert-overlap` | Dragon latent MoE: shared FC1 runs under the dispatch, FC2 under the combine (1-4%) |
| MoE experts | `DRAGON_QUACK_EXPERTS=1` (default) | Routed experts on Quack varlen grouped GEMMs (SonicMoE-style, see below): **-9% step (bench), -15% on real data, -22 GB** vs the TE grouped tensor |
| MoE grouped GEMM | `--moe-use-grouped-tensor` | TE's native grouped GEMM (one cuBLASLt kernel, CUDA split sizes) instead of a loop of per-expert GEMMs (the expert wgrad was 128 tiny GEMMs per layer and microbatch): **-8.6% step time** at 32k, +1 GB, same losses. Only used with `DRAGON_QUACK_EXPERTS=0` (and the fp8 / fallback cases) |
| Python GC | `--manual-gc --manual-gc-interval 100` | Python's automatic GC paused the training loop at random steps (7-8.7 s steps instead of ~5 s): **-9% mean step time** on top of the grouped GEMM |
| Recompute | <= 32k: none; > 32k: `--recompute-granularity full --recompute-method block --recompute-num-layers 8` | At 32k, no recompute fits (161 GB peak) and is **-6%** once the GC spikes are gone. At 64k with the TE experts, 8 recomputed layers fit with the chunked LCE (~236 GB peak at EP4) and are ~7% faster than 12. **With the Quack experts, 64k fits without recompute** (`RECOMPUTE=none`: 237 GB peak, bench): 4.48 s vs 4.58 s (block 4, 222 GB) and 4.72 s (block 8, 200 GB) per 524k-token step, **-5%**; with the base model's real routing (single grouped weight): 4.54 vs 4.84 s, **-6.3%**, 238 GB peak |
| Attention | `--dragon-core-attention fa4` | FlashAttention-4 core attention |
| Loss | `--quack-chunked-lce` | Chunked linear + cross entropy: the logits are never materialized (~40 GB freed) |
| Optimizer | `--bf16 --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather` | |
| Process binding | `torchrun --numa-binding=node` | Each rank on its own Grace NUMA node, ~5% faster |
| Kernel check | `DRAGON_REQUIRE_FAST_KERNELS=1` | Fail instead of silently falling back to slow Mamba-3 / attention paths |
| Mamba-3 kernels | `M3_SM100=1 M3_BWD_V2=1` | sm100 tcgen05 kernels, V2 backward (~2.5% per step). `M3_FWD_SEG` and `M3_BWD_SS` default to `auto` (Split Sequence forward / backward when the cost model predicts a gain: about -12% per Mamba-3 layer fwd+bwd at 64k, -6% at 32k) |

**Measured gains** (dragon-7A1B, 1 node, EP4, 32k packed SFT sequences, GBS 16, same node per comparison, mean of
the last 20 of 25 steps; TFLOP/s counted per document with `seqlen_squared_sum`, MFU against 2.5 PFLOP/s dense BF16):

| Settings | Step time | TFLOP/s/GPU | MFU |
|---|---|---|---|
| Before (block-8 recompute, per-expert GEMMs, automatic GC) | 5.91 s | 277 | 11.1% |
| + `--moe-use-grouped-tensor` | 5.41 s (-8.6%) | 300 | 12.0% |
| + `--manual-gc --manual-gc-interval 100` | 5.05 s (-15%) | 319 | 12.8% |
| + no recompute (<= 32k) | 4.74 s (-20%) | 340 | 13.6% |
| + deferred grad checks, fused geodesic (TE experts, other node) | 4.66 s (-21%) | 346 | 13.8% |
| + Quack experts (`DRAGON_QUACK_EXPERTS=1`, same node as the line above) | 4.24 s (-28%) | 380 | 15.2% |
| + multi-tensor optimizer copies, index-based MoE chunk sort (other node, ref 4.53 s) | 4.35 s | 371 | 14.8% |
| + `--moe-single-grouped-weight` (`NVTE_GROUPED_LINEAR_SINGLE_PARAM=1`, same node as the line above) | 4.06 s (-31%, x1.46) | 399 | 16.0% |
| + launch fusions, thin `TELinear` (`DRAGON_FAST_LINEAR`), fused Mamba-3 B / C prologue (`DRAGON_M3_FUSED_BC`) (other node) | **3.87 s (-34%, x1.53)** | **422** | **16.9%** |

Throughput: GBS 16 x 32k = 524k tokens per step on 4 GPUs, i.e. 22.2k tokens/s/GPU before, **33.8k tokens/s/GPU**
now (bench), **33.8k tokens/s/GPU** on real SFT packs (3.88 s per step, 416 TFLOP/s/GPU, 16.6% MFU; 25.9k with the TE
experts, 5.06 s).

Also in this branch: the DDP NaN / Inf grad checks (`--check-for-nan-in-loss-and-grad`, on by default) are validated
once per step in `finish_grad_sync` instead of with two host syncs per gradient bucket during the last backward
(112 syncs per step). Disabling the checks altogether (`--no-check-for-nan-in-loss-and-grad`) now only gains ~2%;
keep them.

Where the remaining time goes (torch profiler, 32k): the step is CPU-launch bound (~93k kernels per step, 76% shorter
than 10 us, GPU fully idle ~30% of the step), the all-to-all dispatcher needs one device-to-host sync per MoE layer for
its split sizes, and elementwise kernels take as much GPU time as the GEMMs. CUDA graphs do not apply as is: the
all-to-all split sizes, the THD `cu_seqlens` / `max_seqlen` and the per-pack Mamba-3 plans change every step.
Measured on the current defaults (Quack experts, grouped weight): removing the MoE dispatcher's host sync would gain
at most 0.3% (forced static routing A/B), the GPU-driven dispatchers are slower (HybridEP drop-less +7%, +46 GB);
`--timing-log-level 0` (no timer syncs / barriers) is within noise; the Mamba-3 kernels are bound by CUDA-core
operand / epilogue work (12-15% of tensor-core peak) and their knobs (`M3_FWD_SEG`, `M3_BWD_SS*`) are already at their best.

**Checkpoints** (dragon-7A1B, 1 node, model + optimizer = 82 GB, torch_dist): a save blocks ~30 s and a load ~36 s;
resume is exact (same losses after the resume). Writing to the local NVMe RAID (12.7 GB/s) instead of NFS (6.1 GB/s)
does not shorten it: the time is in Megatron's save pipeline (~0.9 GB/s per rank). `--async-save
--use-persistent-ckpt-worker --async-ckpt-use-cpu-shm` (needs `nvidia-resiliency-ext`, unpacked in
`$DRAGON_ROOT/env/nvrx-0.7.1`, add it to `PYPRE`) blocks ~17 s and slows the next two steps by ~6 s; without
`--async-ckpt-use-cpu-shm` the CUDA-IPC worker runs out of GPU memory. `--dist-ckpt-optim-fully-reshardable` saves in 56 s.

**Q16 SSM state** (train with the state precision vLLM serves with, `OLALA_SSM_Q16=1`):

```bash
--mamba3-state-q16                    # M3_STATE_Q16=1: the carried state is Q16-quantized every chunk, straight-through gradients
--mamba3-state-q16-chunk 256          # quantization interval (32 | 64 | 128 | 256); 256 = vLLM's chunked prefill
```

Cost: about zero on step time and +~3 GB peak memory at 32k; loss within noise of the fp32 state over 250 iterations.

**Positions and long context.** Positions restart at each document (`cu_seqlens`, intra-document masking); there is
no artificial window any more (`--artificial-seq-len` was removed). Keep the scalable-softmax clamp equal to what
inference uses:

```bash
--scalable-softmax-max-pos -1         # log(pos) grows without clamp (vLLM: hf_overrides sliding_window_size=0)
                                      # or N > 0: clamp at N (vLLM: sliding_window_size=N); 0 = clamp at the attention window
```

**RL (rollouts from vLLM, logprobs from Megatron).** With these, verl's `rollout_probs_diff_mean` goes from
0.0074 to 0.0042 with Q16 on both sides:

```bash
--lce-fp32-logits                     # fp32 logits in the fused loss (vLLM: OLALA_LM_HEAD_FP32=1); +23% on the loss kernel only
--moe-enable-routing-replay           # replay the experts vLLM routed to (works with --moe-router-fusion)
```

**Environment switches** (defaults are the tuned settings):

| Variable | Default | Effect |
|---|---|---|
| `DRAGON_PAD_LINEAR_IN` | `1` | Attention `linear_in` padded 907 -> 912 rows per super head, so cuBLAS picks the sm100 GEMMs. `0` = TE's Linear |
| `DRAGON_FUSED_QSCALE` | `1` | Scalable-softmax query scaling in one bf16 pass, no fp32 intermediate |
| `M3_BWD_SS` / `M3_FWD_SEG` | `auto` | `1` / `0` force the Split Sequence backward / segment forward on or off |
| `DRAGON_QUACK_EXPERTS` | `1` | Routed experts on Quack varlen grouped GEMMs (megatron/core/dragon/quack_experts.py): no 256-token padding per expert, relu² + router-prob scaling in the GEMM epilogues, d(prob) in the dgrad epilogue, one varlen-K GEMM per weight gradient accumulated into main_grad. 32k: -9% step (bench), -15% on real data, -22 GB peak memory, same losses. Falls back to TE (one warning) for fp8/fp4, expert TP, other activations, bias, offloading / moe_act recompute. `0` = TE grouped tensor path |
| `DRAGON_OPT_FOREACH` | `1` | Distributed optimizer: bf16 -> fp32 main-grad and fp32 -> bf16 param copies as multi-tensor copies (~100 shards per kernel) instead of one kernel per parameter shard (thousands with 64 local experts): copies 83 -> 13 ms per step, bitwise the same. `0` = per-parameter loops |
| `DRAGON_MOE_IDX_SORT` | `1` | All-to-all dispatcher: the sort / unsort of the received chunks by local expert as one row permutation per layer and microbatch (megatron/core/dragon/moe_chunk_sort.py) instead of TE's sort_chunks_by_index rebuilding its row map 4 times; 741 -> 502 us per layer, bitwise the same. `0` = TE fused sort |
| `NVTE_GROUPED_LINEAR_SINGLE_PARAM` | unset | `1` with `--moe-single-grouped-weight`: one [E, F, K] parameter per expert matrix instead of 64 (TE GroupedTensor; Quack experts use it directly, no per-call weight stacks). Optimizer step 141 -> 22-48 ms, **-6.7% step (bench), -11% on real data**, same losses. Model checkpoints keep the per-expert keys (a `--finetune` start from any checkpoint works). To switch a running training: resume it once as is with `--dist-ckpt-optim-fully-reshardable` and let it save (per-parameter optimizer state, 56 s save), then resume with the grouped weight (the fully reshardable state is split / joined per expert, so it loads into the grouped layout; later saves go back to the bucket format). Validated: same losses as the per-expert resume over 10 iterations, grouped checkpoints resume exactly (save 30 s, load 19 s) |
| `DRAGON_M3_FUSED_ADT` | `1` | Mamba-3: the decay / step-size prologue (`-softplus(A)` clamp, `softplus(dt + dt_bias)`, product) as one Triton kernel forward and one backward instead of ~8 / ~12, and the fp32 casts of the six small Mamba-3 parameters grouped (megatron/core/dragon/mamba3_adt.py); bitwise the same except the last bits of d dt_bias. `0` = eager |
| `DRAGON_QUACK_SMALL_WGRAD_M` | `1024` | Quack experts: below this many routed tokens on the rank, the expert weight gradients use a small Triton kernel instead of Quack's varlen-K GEMM, which intermittently hits an illegal address with a few tokens (1-129 seen, e.g. 1 token on 1 of 64 experts in heal runs; depends on the memory layout and the preceding calls). fp32 accumulation into the same main_grad buffers, same accuracy; rare and tiny, no cost. `0` = always Quack |
| `DRAGON_M3_FUSED_BC` | `1` | Mamba-3: split of the in_proj_dyn output, the B / C RMSNorms, their layout and the fp32 angle cast as one Triton kernel forward and one backward instead of ~8 kernels and a dozen Python calls (megatron/core/dragon/mamba3_bc.py; host time of that block 310 -> 55 µs forward, 700 -> 290 µs forward+backward). Angles and norm-weight gradients bitwise the same; B / C / their input gradient differ in ~1e-5 of the elements by one bf16 ulp (rsqrt reduction order). Falls back to the eager path with sequence parallelism. `0` = eager |
| `DRAGON_FAST_LINEAR` | `1` | Plain bf16 `TELinear` layers without TP (attention / Mamba / router projections) skip TE's per-call module logic and call the same cuBLASLt GEMMs directly (megatron/core/dragon/fast_linear.py), honouring the fork's `alpha_fwd` / `alpha_bwd`: bitwise the same forward and backward, ~30 µs less host time per call, ~1.3% per 32k step. Falls back to TE's forward with fp8 / fp4, TP > 1, userbuffers, delayed wgrad or offloading. `DRAGON_FAST_LINEAR_BWD=quack` runs the backward GEMMs on Quack (~1e-5 relative, ~2.4% slower than cuBLAS here); `DRAGON_FAST_LINEAR_CHECK=1` runs both forwards on each layer's first call and prints the max difference (debug) |
| `DRAGON_GEODESIC_TRITON` | `1` | Fused geodesic residual update: vLLM's forward kernel (bitwise the same as inference) + a fused backward; fwd+bwd 283 vs 418 us per call, -0.9% step at 32k. `0` = torch.compile'd eager formula |

**Not recommended** (measured on GB300): `--overlap-moe-expert-parallel-comm` (EP A2A overlap schedule, slower
than the settings above and incompatible with block recompute), activation offloading (slower than recompute-8),
`--overlap-dispatch-backward-with-experts-wgrad` (neutral), MXFP8 on the MoE experts
(`--fp8-format e4m3 --fp8-recipe mxfp8 --fp8-mlp-only`: 5.75 s vs 4.78 s per step at 32k, +20%: the quantize /
transpose kernels cost more than the expert GEMMs save at this size). `--micro-batch-size` must stay 1 with packed
SFT data (the collate cannot stack packs with different document counts). Larger microbatches would not help much anyway: at equal tokens per step (bench, Quack experts, same node), 64k x 8 runs 4.48 s vs 4.33 s for 32k x 16 (+3.6%, the synthetic 64k packs hold longer documents: 380 vs 373 TFLOP/s/GPU, i.e. at best ~2% from fewer launches per token).

**Quack experts and precision-aware optimizer** (32k, 1 node, EP4, same node; real data = finetune from the base
checkpoint, 40 iterations, losses equal to 1e-4 at every iteration):

| Arm | Bench step | Real-data step | TFLOP/s/GPU (real) | Peak memory |
|---|---|---|---|---|
| TE grouped tensor (`DRAGON_QUACK_EXPERTS=0`) | 4.66 s | 5.06 s | 318 | 161 GB |
| `DRAGON_QUACK_EXPERTS=1` (default) | 4.24 s | 4.32 s | 373 | 138 GB |
| `--use-precision-aware-optimizer` | 4.62 s (other node, ref 4.71-4.78) | 4.81 s | 335 | |

The precision-aware optimizer changes the layout of the saved optimizer state: check that existing checkpoints
resume before switching a running training. Measured and not useful here: HybridEP (+2.5%) and DeepEP (+58%)
dispatchers, no `--overlap-param-gather` (neutral), shared-expert overlap (neutral), router padding (fp8 only).

**CUDA graphs** (`--cuda-graph-impl transformer_engine --cuda-graph-modules attn moe_router`, with
`NCCL_GRAPH_REGISTER=0`): supported and loss-exact, but not faster here (32k: `moe_router` 4.50 vs 4.50 s,
`attn moe_router` 4.63 vs 4.47 s). Attention layers are captured with fixed-size packed metadata
(`--cuda-graph-thd-max-packed-sequences`, default 512 documents; packs with more documents, or a changed attention
window, run eagerly); the MoE dispatch / experts / combine stay eager (all-to-all), `moe_preprocess` is incompatible
with the shared-expert overlap, and Mamba-3 layers are not capturable (host-planned chunk layouts). The profile shows
why: GPU idle time is launch overhead of the MoE expert path (~25%), the optimizer (~15%) and the backward thread,
Mamba only ~9% and attention ~1%.

### SFT script (dragon-7A1B, GB300)

[`examples/dragon/sft_7a1b_gb300.sbatch`](examples/dragon/sft_7a1b_gb300.sbatch) finetunes dragon-7A1B with all the
settings above (architecture flags in [`examples/dragon/model_7a1b.args`](examples/dragon/model_7a1b.args)): EP = GPUs
per node with the all-to-all dispatcher, Quack experts on the single grouped expert weight, no recompute up to 64k,
FA4, chunked LCE, manual GC, NUMA binding, CompleteP learning rates (pretraining LRs x `LR_FACTOR`).

```bash
export SQSH=/path/to/pytorch-26.10-py3.sqsh VENV=/path/to/venv-26.10-v020 \
       MAMBA=/path/to/mamba (branch sm100-gb300) M3_BUILD=/path/to/mamba3-cuda-build \
       SFT_TOKENIZER=/path/to/tokenizer LOAD_FROM=/path/to/dragon-7A1B-base SFT_DATA=/path/to/packed_sft.jsonl \
       RUNS=/path/to/runs
sbatch --partition=<partition> --output=<log> --export=ALL,SEQ_LEN=32768,GBS=16,SFT_ITERS=1000 \
       examples/dragon/sft_7a1b_gb300.sbatch
```

The script resumes from `$RUNS/$EXP_NAME` when it holds a checkpoint, else it finetunes `$LOAD_FROM`. Options (env):
`SEQ_LEN`, `GBS`, `SFT_ITERS`, `WARMUP_ITERS`, `LR_FACTOR`, `SAVE_INTERVAL`, `NO_SAVE=1`, `BENCH=1` (random init,
timing), `EP` (scale with the nodes, `sbatch --nodes=N`), `RECOMPUTE` (`none` up to 64k, `block` above),
`GROUPED_WEIGHT` (1), `ASYNC_SAVE=1` with `NVRX=<nvidia-resiliency-ext dir>` (worth it at 32k only, see Checkpoints),
`EXTRA_ARGS`, `CONTAINER_MOUNTS`.
For RL logprobs matching vLLM, add `EXTRA_ARGS="--mamba3-state-q16 --mamba3-state-q16-chunk 256
--scalable-softmax-max-pos -1 --lce-fp32-logits --moe-enable-routing-replay"` (see above).

## About

This repository contains two components: **Megatron-LM** and **Megatron Core**.

**Megatron-LM** is a reference example that includes Megatron Core plus pre-configured training scripts, ideal for research teams, learning distributed training, and quick experimentation.

**Megatron Core** is a composable library with GPU-optimized building blocks for custom training frameworks. It provides transformer building blocks, advanced parallelism strategies (TP, PP, DP, EP, and CP), mixed precision support (FP16, BF16, FP8, and FP4), and model architectures, ideal for framework developers and ML engineers building custom training pipelines.

**[Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)** provides bidirectional Hugging Face ↔ Megatron checkpoint conversion with production-ready recipes.

## Getting Started

**Install from PyPI:**

```bash
uv pip install megatron-core
```

**Or clone and install from source:**

```bash
git clone https://github.com/NVIDIA/Megatron-LM.git
cd Megatron-LM
uv pip install -e .
```

> **Note:** Building from source can use a lot of memory. If the build runs out of memory, limit parallel compilation jobs by setting `MAX_JOBS` (for example, `MAX_JOBS=4 uv pip install -e .`).

For NVIDIA GPU Cloud (NGC) container setup and all installation options, review the **[Installation Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/install.html)**.

- **[Your First Training Run](https://docs.nvidia.com/megatron-core/developer-guide/latest/get-started/quickstart.html)** - End-to-end training examples with data preparation
- **[Parallelism Strategies](https://docs.nvidia.com/megatron-core/developer-guide/latest/user-guide/parallelism-guide.html)** - Scale training across GPUs with TP, PP, DP, EP, and CP
- **[Contribution Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/developer/contribute.html)** - How to contribute to Megatron Core
- **[Style Guide](style-guide.md)** - Python style overrides

# Latest News

- **[2026/05]** **[DeepSeek-V4 initial support](https://github.com/NVIDIA/Megatron-LM/issues/4468)** - Megatron Core's `dev` branch includes the initial DeepSeek-V4 implementation; Megatron Bridge provides [conversion, inference, and pretraining recipes](https://github.com/NVIDIA-NeMo/Megatron-Bridge/tree/main/examples/models/deepseek_v4).
- **[2026/04]** **[Advancing Emerging Optimizers for Accelerated LLM Training with NVIDIA Megatron](https://developer.nvidia.com/blog/advancing-emerging-optimizers-for-accelerated-llm-training-with-nvidia-megatron/)** - Muon and other emerging optimizers are now supported in Megatron Core via the new **[Emerging-Optimizers](https://github.com/NVIDIA-NeMo/Emerging-Optimizers)** library.
- **[2026/03]** **[Scalable Training of Mixture-of-Experts Models with Megatron Core](https://arxiv.org/abs/2603.07685)** - Technical report on scaling MoE training with integrated optimizations for memory, communication, and computation.
- **[2026/03]** **[Implementing Falcon-H1 Hybrid Architecture in Megatron Core](https://developer.nvidia.com/blog/implementing-falcon-h1-hybrid-architecture-in-nvidia-megatron-core/)** - Technology Innovation Institute (TII) contributes Falcon-H1 hybrid transformer-Mamba architecture and BitNet ternary quantization support to Megatron Core.
- **[2026/03]** **[Megatron Core Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/4003)** - Roadmap for upcoming Megatron Core features and improvements.
- **[2026/03]** **Deprecating Python 3.10 support:** The upcoming 0.17.0 release drops Python 3.10 support. Downstream applications must raise their lower boundary to 3.12 to stay compatible with Megatron Core.
- **[2026/01]** **[Dynamic Context Parallelism](https://developer.nvidia.com/blog/speeding-up-variable-length-training-with-dynamic-context-parallelism-and-nvidia-megatron-core/)** - Up to 1.48x speedup for variable-length sequence training with adaptive CP sizing.
- **[2025/12]** **Megatron Core development has moved to GitHub.** All development and CI now happen in the open, and community contributions are welcome.
- **[2025/10]** **[Megatron Dev Branch](https://github.com/NVIDIA/Megatron-LM/tree/dev)** - Early access branch with experimental features.
- **[2025/10]** **[Megatron Bridge](https://github.com/NVIDIA-NeMo/Megatron-Bridge)** - Bidirectional converter for interoperability between Hugging Face and Megatron checkpoints, featuring production-ready recipes for popular models.
- **[2025/08]** **[Mixture of Experts (MoE) Q3–Q4 2025 Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/1729)** - Comprehensive roadmap for MoE features including DeepSeek-V3, Qwen3, advanced parallelism strategies, FP8 optimizations, and Blackwell performance enhancements.
- **[2025/08]** **[GPT-OSS Model](https://github.com/NVIDIA/Megatron-LM/issues/1739)** - Megatron Core integrates advanced features including YaRN RoPE scaling, attention sinks, and custom activation functions.
- **[2025/06]** **[Megatron MoE Model Zoo](https://github.com/yanring/Megatron-MoE-ModelZoo)** - Best practices and optimized configurations for training DeepSeek-V3, Mixtral, and Qwen3 MoE models with performance benchmarking and checkpoint conversion tools.

[Previous News](docs/discussions/README.md#previous-news)

# Project Structure

```
Megatron-LM/
├── megatron/
│   ├── core/                    # Megatron Core (kernels, parallelism, building blocks)
│   │   ├── models/              # Transformer models
│   │   ├── transformer/         # Transformer building blocks
│   │   ├── tensor_parallel/     # Tensor parallelism
│   │   ├── pipeline_parallel/   # Pipeline parallelism
│   │   ├── distributed/         # Distributed training (FSDP, DDP)
│   │   ├── optimizer/           # Optimizers
│   │   ├── datasets/            # Dataset loaders
│   │   ├── inference/           # Inference engines and server
│   │   └── export/              # Model export (example: TensorRT-LLM)
│   ├── training/                # Training scripts
│   ├── legacy/                  # Legacy components
│   ├── post_training/           # Post-training (quantization, distillation, pruning, etc.)
│   └── rl/                      # Reinforcement learning (including RLHF)
├── examples/                    # Ready-to-use training examples
├── tools/                       # Utility tools
├── tests/                       # Comprehensive test suite
└── docs/                        # Documentation
```

# Performance Benchmarking

For the latest performance benchmarking results, refer to [NVIDIA Megatron Bridge Performance Summary](https://docs.nvidia.com/nemo/megatron-bridge/latest/performance-summary.html).

The codebase efficiently trains models from 2B to 462B parameters across thousands of GPUs, achieving up to **47% Model FLOP Utilization (MFU)** on H100 clusters.

![Model table](images/model_table.png)

**Benchmark Configuration:**

- **Vocabulary size**: 131,072 tokens
- **Sequence length**: 4,096 tokens
- **Model scaling**: Varied hidden size, attention heads, and layers to achieve target parameter counts
- **Communication optimizations**: Fine-grained overlapping with DP (`--overlap-grad-reduce`, `--overlap-param-gather`), TP (`--tp-comm-overlap`), and PP (enabled by default)

**Key Results:**

- **6,144 H100 GPUs**: Successfully benchmarked 462B parameter model training.
- **Superlinear scaling**: MFU increases from 41% to 47–48% with model size.
- **End-to-end measurement**: Throughputs include all operations (data loading, optimizer steps, communication, and logging).
- **Production ready**: Full training pipeline with checkpointing and fault tolerance.
- *Note: Performance results measured without training to convergence*

## Weak Scaling Results

The weak scaled results show superlinear scaling (MFU increases from 41% for the smallest model considered to 47–48% for the largest models); this is because larger GEMMs have higher arithmetic intensity and are consequently more efficient to execute.

![Weak scaling](images/weak_scaling.png)

## Strong Scaling Results

This test strong scales the standard GPT-3 model (slightly more than 175 billion parameters due to larger vocabulary size) from 96 H100 GPUs to 4,608 GPUs, using the same batch size of 1,152 sequences throughout. Communication becomes more exposed at larger scale, leading to a reduction in MFU from 47% to 42%.

![Strong scaling](images/strong_scaling.png)

# Roadmaps

- **[2026 Q2 Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/4997)**
- **[2026 Q2 MoE-Specific Roadmap](https://github.com/NVIDIA/Megatron-LM/issues/4815)** [`dev` branch first developments]

# Resources

## Getting Help

- 📖 **[Documentation](https://docs.nvidia.com/megatron-core/developer-guide/latest/index.html)** - Official guides and API reference
- 🐛 **[Issues](https://github.com/NVIDIA/Megatron-LM/issues)** - Bug reports and feature requests

## Contributing

Contributions are welcome. Ways to contribute:

- 🐛 **Report bugs** - Help improve reliability
- 💡 **Suggest features** - Shape the future of Megatron Core
- 📝 **Improve docs** - Make Megatron Core more accessible
- 🔧 **Submit PRs** - Contribute code improvements

**→ [Contributing Guide](https://docs.nvidia.com/megatron-core/developer-guide/latest/developer/contribute.html)**

## Citation

If you use Megatron in your research or project, use the following citation:

```bibtex
@article{megatron-lm,
  title={Megatron-LM: Training Multi-Billion Parameter Language Models Using Model Parallelism},
  author={Shoeybi, Mohammad and Patwary, Mostofa and Puri, Raul and LeGresley, Patrick and Casper, Jared and Catanzaro, Bryan},
  journal={arXiv preprint arXiv:1909.08053},
  year={2019}
}
```
