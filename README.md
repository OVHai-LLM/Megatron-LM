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
| Recompute | `--recompute-granularity full --recompute-method block --recompute-num-layers 8` | With the chunked LCE, 8 recomputed layers fit (~236 GB peak at EP4) and are ~7% faster than 12 |
| Attention | `--dragon-core-attention fa4` | FlashAttention-4 core attention |
| Loss | `--quack-chunked-lce` | Chunked linear + cross entropy: the logits are never materialized (~40 GB freed) |
| Optimizer | `--bf16 --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather` | |
| Process binding | `torchrun --numa-binding=node` | Each rank on its own Grace NUMA node, ~5% faster |
| Kernel check | `DRAGON_REQUIRE_FAST_KERNELS=1` | Fail instead of silently falling back to slow Mamba-3 / attention paths |
| Mamba-3 kernels | `M3_SM100=1 M3_BWD_V2=1` | sm100 tcgen05 kernels, V2 backward (~2.5% per step). `M3_FWD_SEG` and `M3_BWD_SS` default to `auto` (Split Sequence forward / backward when the cost model predicts a gain: about -12% per Mamba-3 layer fwd+bwd at 64k, -6% at 32k) |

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

**Not recommended** (measured on GB300): `--overlap-moe-expert-parallel-comm` (EP A2A overlap schedule, slower
than the settings above and incompatible with block recompute), activation offloading (slower than recompute-8),
`--overlap-dispatch-backward-with-experts-wgrad` (neutral).

### Example (1 node, 4 GPUs)

```bash
export M3_SM100=1 M3_BWD_V2=1 DRAGON_REQUIRE_FAST_KERNELS=1
torchrun --numa-binding=node --nnodes 1 --nproc_per_node 4 pretrain_dragon.py \
  $MODEL_ARGS \
  --tensor-model-parallel-size 1 --expert-model-parallel-size 4 --expert-tensor-parallel-size 1 \
  --moe-token-dispatcher-type alltoall --moe-grouped-gemm --moe-permute-fusion --moe-router-fusion \
  --moe-shared-expert-overlap \
  --recompute-granularity full --recompute-method block --recompute-num-layers 8 \
  --dragon-core-attention fa4 --quack-chunked-lce \
  --mamba3-state-q16 --mamba3-state-q16-chunk 256 \
  --scalable-softmax-max-pos -1 \
  --bf16 --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather \
  --seq-length 65536 --max-position-embeddings 65536 --micro-batch-size 1 --global-batch-size 16 \
  $DATA_ARGS $OPTIMIZER_ARGS $CHECKPOINT_ARGS
```

`$MODEL_ARGS` is the architecture of the checkpoint (layers, mixer pattern, heads, MoE sizes).
On 1 node at GBS 16 x 64k this runs at about 9.5 s per step.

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
