#!/bin/bash
#SBATCH --job-name=dragon-sft
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --gres=gpu:4
#SBATCH --cpus-per-task=144
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=24:00:00
#
# Supervised finetuning of dragon-7A1B on GB300 nodes (4 GPUs each) with the fastest measured settings
# (README "Dragon on GB300"): 32k packed SFT, 1 node: ~3.9 s / 524k-token step, ~415 TFLOP/s/GPU, 16.6% MFU.
#
#   sbatch [--nodes=N] [--partition=...] [--output=...] examples/dragon/sft_7a1b_gb300.sbatch
#
# Everything is set by environment variables (sbatch --export=ALL,VAR=value or export before sbatch):
#   paths    SQSH (container image, required), VENV (python venv inside it, required), LOAD_FROM (checkpoint to finetune,
#            required unless BENCH=1), SFT_DATA (packed SFT jsonl or "w1 p1 w2 p2" blend, required unless BENCH=1),
#            SFT_TOKENIZER (HF tokenizer dir, required), RUNS (run directories, default ./runs), EXP_NAME,
#            MAMBA (mamba checkout with the sm100 Mamba-3 kernels, prepended to PYTHONPATH), M3_BUILD (its CUDA build dir),
#            CONTAINER_MOUNTS (default: the parent of this repo), JIT_WARM (optional tarball of JIT caches)
#   training SEQ_LEN (32768) GBS (16 packs) SFT_ITERS (1000) WARMUP_ITERS (50) LR_FACTOR (0.05 x the pretraining LRs)
#            WEIGHT_DECAY (0.0625) SAVE_INTERVAL (250) NO_SAVE=1 BENCH=1 (random init, timing only) EXTRA_ARGS
#   layout   EP (4 = GPUs per node; scale it with the nodes) TP (1) RECOMPUTE (none up to 64k, else block)
#            RECOMPUTE_LAYERS (8) GROUPED_WEIGHT (1) ASYNC_SAVE (0) NVRX (nvidia-resiliency-ext dir, for ASYNC_SAVE=1)
#
# Resuming: when $RUNS/$EXP_NAME holds a checkpoint the run resumes from it, else it finetunes $LOAD_FROM (model only).
# GROUPED_WEIGHT=1 stores each expert matrix as one [E, F, K] parameter (-11% step on real data); a run saved with
# GROUPED_WEIGHT=0 switches to it after one save with EXTRA_ARGS=--dist-ckpt-optim-fully-reshardable (README).
set -uo pipefail

REPO=${MEGATRON:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." 2>/dev/null && pwd)}
[ -f "$REPO/pretrain_dragon.py" ] || REPO=$(cd "$SLURM_SUBMIT_DIR" && git rev-parse --show-toplevel 2>/dev/null)
[ -f "$REPO/pretrain_dragon.py" ] || { echo "set MEGATRON=<this repo>"; exit 1; }
: "${SQSH:?set SQSH to the container image}" "${VENV:?set VENV to the python venv}"
: "${SFT_TOKENIZER:?set SFT_TOKENIZER to the tokenizer dir}"
if [ "${BENCH:-0}" != 1 ]; then : "${LOAD_FROM:?set LOAD_FROM}" "${SFT_DATA:?set SFT_DATA}"; fi

TP=${TP:-1}; EP=${EP:-4}; PP=1; CP=1
GBS=${GBS:-16}; SEQ_LEN=${SEQ_LEN:-32768}
SFT_ITERS=${SFT_ITERS:-1000}; WARMUP_ITERS=${WARMUP_ITERS:-50}; LR_FACTOR=${LR_FACTOR:-0.05}
# Without recompute 64k fits with the Quack experts (238 GB peak at EP4) and is 6.3% faster than block-8 recompute
RECOMPUTE=${RECOMPUTE:-$([ $SEQ_LEN -le 65536 ] && echo none || echo block)}; RECOMPUTE_LAYERS=${RECOMPUTE_LAYERS:-8}
GROUPED_WEIGHT=${GROUPED_WEIGHT:-1}
RUNS=${RUNS:-$PWD/runs}
EXP_NAME=${EXP_NAME:-sft-7a1b-s${SEQ_LEN}-gbs${GBS}-ep${EP}}
RUN_DIR=$RUNS/$EXP_NAME
mkdir -p "$RUN_DIR"

MODEL_ARGS=$(grep -v '^#' "$REPO/examples/dragon/model_7a1b.args" | tr '\n' ' ')

# CompleteP parametrization over the pretraining horizon: the per-group LRs are the pretraining ones x LR_FACTOR
lr() { python3 -c "print($1 * $LR_FACTOR)"; }
OPT_ARGS=(--optimizer adam --use-completedp --completedp-alpha 0.5 --completedp-train-iters 759570
          --train-iters-base 46000 --hidden-size-base 1024 --layers-mixer-config-base MMMMVMMMMVMM
          --lr $(lr 0.0032) --lr-expert $(lr 0.0022) --lr-emb $(lr 0.001) --lr-head $(lr 0.0005) --lr-scalar $(lr 0.003)
          --min-lr 0.0 --lr-warmup-iters $WARMUP_ITERS --lr-decay-iters $SFT_ITERS --lr-decay-style cosine
          --clip-grad 1.0 --weight-decay ${WEIGHT_DECAY:-0.0625}
          --bf16 --use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather)

# EP = GPUs per node with the all-to-all dispatcher (best of the EP sweep; GPU-driven dispatchers measured slower),
# fused routing / permutation, shared-expert FC1/FC2 overlapped with dispatch / combine, manual Python GC
PAR_ARGS=(--tensor-model-parallel-size $TP --pipeline-model-parallel-size $PP --context-parallel-size $CP
          --expert-model-parallel-size $EP --expert-tensor-parallel-size 1
          --moe-token-dispatcher-type alltoall --moe-grouped-gemm --moe-permute-fusion --moe-router-fusion
          --moe-use-grouped-tensor --moe-shared-expert-overlap
          --manual-gc --manual-gc-interval 100)
[ $TP -gt 1 ] && PAR_ARGS+=(--sequence-parallel)
[ "$GROUPED_WEIGHT" = 1 ] && PAR_ARGS+=(--moe-single-grouped-weight)
case $RECOMPUTE in
    none) ;;
    block) PAR_ARGS+=(--recompute-granularity full --recompute-method block --recompute-num-layers $RECOMPUTE_LAYERS) ;;
    full) PAR_ARGS+=(--recompute-granularity full --recompute-method uniform --recompute-num-layers 1) ;;
    *) echo "unknown RECOMPUTE=$RECOMPUTE"; exit 1 ;;
esac

TRAIN_ARGS=(--sft --seq-length $SEQ_LEN --max-position-embeddings $SEQ_LEN --slw-end ${SLW_END:-$SEQ_LEN}
            --micro-batch-size 1 --global-batch-size $GBS --train-iters $SFT_ITERS
            --dragon-core-attention fa4 --quack-chunked-lce
            --tokenizer-type SFTTokenizer --tokenizer-model $SFT_TOKENIZER --sft-tokenizer-prompt-format dragon
            --vocab-size 151936 --make-vocab-size-divisible-by 128
            --data-cache-path $RUN_DIR/data_cache --eval-iters 0 --eval-interval 1000000
            --log-interval ${LOG_INTERVAL:-1} --log-throughput --timing-log-level 1
            --tensorboard-dir $RUN_DIR/tensorboard --distributed-timeout-minutes 30)
if [ "${BENCH:-0}" = 1 ]; then
    SFT_DATA=${SFT_DATA:-}; [ -n "$SFT_DATA" ] || { echo "BENCH=1 still needs SFT_DATA (packs to time)"; exit 1; }
fi
TRAIN_ARGS+=(--train-data-path $( [ $(echo $SFT_DATA | wc -w) = 1 ] && echo "1.0 $SFT_DATA" || echo "$SFT_DATA"))

CKPT_ARGS=()
if [ "${BENCH:-0}" != 1 ]; then
    if [ -f "$RUN_DIR/latest_checkpointed_iteration.txt" ]; then CKPT_ARGS=(--load $RUN_DIR)
    else CKPT_ARGS=(--load $LOAD_FROM --finetune); fi
    CKPT_ARGS+=(--ckpt-format torch_dist)
    [ "${NO_SAVE:-0}" = 1 ] || CKPT_ARGS+=(--save $RUN_DIR --save-interval ${SAVE_INTERVAL:-250})
    # async save (nvidia-resiliency-ext): at 32k ~17 s blocking + ~6 s slower next steps instead of ~30 s per 82 GB
    # save; the CPU shared-memory copy avoids the CUDA-IPC worker running out of GPU memory. Not worth it at 64k
    # without recompute (GPU memory nearly full: ~23 s blocking + one ~14 s slower step)
    [ "${ASYNC_SAVE:-0}" = 1 ] && CKPT_ARGS+=(--async-save --use-persistent-ckpt-worker --async-ckpt-use-cpu-shm)
fi

ALL_ARGS="$MODEL_ARGS ${OPT_ARGS[*]} ${PAR_ARGS[*]} ${TRAIN_ARGS[*]} ${CKPT_ARGS[*]} ${EXTRA_ARGS:-}"
echo "[$EXP_NAME] nodes=$SLURM_JOB_NUM_NODES repo=$REPO $(date)"; echo "$ALL_ARGS" | tee "$RUN_DIR/args_${SLURM_JOB_ID}.txt"

# Container launch: one task per node, torchrun with 4 GPUs, each rank bound to its Grace NUMA node (~5% faster)
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -n1)
export MASTER_PORT=$((20000 + SLURM_JOB_ID % 20000))
PYPATH=$REPO; [ -n "${MAMBA:-}" ] && PYPATH=$MAMBA:$PYPATH; [ "${ASYNC_SAVE:-0}" = 1 ] && [ -n "${NVRX:-}" ] && PYPATH=$NVRX:$PYPATH
INNER=$RUN_DIR/.launch_${SLURM_JOB_ID}.sh
cat > "$INNER" <<EOF
#!/bin/bash
export HOME=/tmp/dragon-\$(id -u) LC_ALL=C.UTF-8 CUDA_HOME=/usr/local/cuda
export J=/tmp/dragon-jit-\$(id -u); mkdir -p \$HOME \$J
[ -n "${JIT_WARM:-}" ] && [ -f "${JIT_WARM:-}" ] && [ ! -f \$J/.warm ] && tar xf ${JIT_WARM:-/dev/null} -C \$J 2>/dev/null && touch \$J/.warm
export TRITON_CACHE_DIR=\$J/triton TILELANG_CACHE_DIR=\$J/tilelang TVM_FFI_CACHE_DIR=\$J/tvm_ffi
export CUTE_DSL_CACHE_DIR=\$J/cute_dsl TORCH_EXTENSIONS_DIR=\$J/torch_extensions
source $VENV/bin/activate
export PYTHONPATH=$PYPATH
# sm100 Mamba-3 kernels (V2 backward), fail instead of falling back to slow kernels
export M3_SM100=1 M3_BWD_V2=1 ${M3_BUILD:+M3_CUDA_BUILD_DIR=$M3_BUILD} DRAGON_REQUIRE_FAST_KERNELS=1
# single grouped expert weight (TE GroupedTensor) for --moe-single-grouped-weight
export NVTE_GROUPED_LINEAR_SINGLE_PARAM=$GROUPED_WEIGHT
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1
export CUDA_DEVICE_MAX_CONNECTIONS=1 TORCH_NCCL_ASYNC_ERROR_HANDLING=1 NCCL_NVLS_ENABLE=1
export PYTORCH_CUDA_ALLOC_CONF=\${PYTORCH_CUDA_ALLOC_CONF:-expandable_segments:True}
cd $REPO
exec python -m torch.distributed.run --numa-binding=node --nnodes=\$SLURM_JOB_NUM_NODES --nproc_per_node=4 \
    --node_rank=\$SLURM_NODEID --master_addr=$MASTER_ADDR --master_port=$MASTER_PORT pretrain_dragon.py $ALL_ARGS
EOF
chmod +x "$INNER"
srun --ntasks-per-node=1 --cpu-bind=none --container-image=$SQSH \
    --container-mounts=${CONTAINER_MOUNTS:-$(dirname "$REPO"):$(dirname "$REPO")} --no-container-mount-home \
    --container-workdir=$REPO --export=ALL bash "$INNER" 2>&1 | tee "$RUN_DIR/log_${SLURM_JOB_ID}.txt"
