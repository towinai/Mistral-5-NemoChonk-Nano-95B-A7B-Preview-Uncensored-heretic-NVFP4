#!/bin/bash
# usage: PROFILE=mixed-a16|a16|w4a4-mixed|w4a4-fast|w4a4-bf16 MODEL_DIR=/path/to/this/repo GPU=0 ./serve.sh
# mixed-a16 (default): experts with BF16 activations (humming), FP8 for the trunk groups that cost no quality, BF16 o_proj / latent / shared experts / head.
# a16:         experts with BF16 activations, trunk and head in BF16 (highest fidelity).
# w4a4-*:      experts with 4-bit activations (FlashInfer CUTLASS), the setting of the community SM12x recipe.
#   w4a4-mixed = same trunk as mixed-a16; w4a4-fast = every trunk linear and the head in FP8 (+17e-3 drift); w4a4-bf16 = BF16 trunk and head.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
MODEL_DIR=${MODEL_DIR:?set MODEL_DIR}; PROFILE=${PROFILE:-mixed-a16}; GPU=${GPU:-0}; PORT=${PORT:-8000}
CTX=${CTX:-65536}; SEQS=${SEQS:-32}; MEM=${MEM:-0.90}; MTP=${MTP:-1}
KEEP='\.self_attn\.o_proj$,\.mlp\.routed_expert_(down|up)_proj$,\.mlp\.shared_experts\.'
case $PROFILE in
  mixed-a16)  ENVS=(-e NEMO_TRUNK=fp8 -e NEMO_FP8_HEAD=0 -e "NEMO_KEEP_BF16=$KEEP" -e NEMO_EXPERT_A16=1); BACKEND=humming;;
  a16)        ENVS=(-e NEMO_TRUNK=bf16 -e NEMO_FP8_HEAD=0 -e NEMO_EXPERT_A16=1); BACKEND=humming;;
  w4a4-mixed) ENVS=(-e NEMO_TRUNK=fp8 -e NEMO_FP8_HEAD=0 -e "NEMO_KEEP_BF16=$KEEP"); BACKEND=flashinfer_cutlass;;
  w4a4-fast)  ENVS=(-e NEMO_TRUNK=fp8 -e NEMO_FP8_HEAD=1); BACKEND=flashinfer_cutlass;;
  w4a4-bf16)  ENVS=(-e NEMO_TRUNK=bf16 -e NEMO_FP8_HEAD=0); BACKEND=flashinfer_cutlass;;
  *) echo "unknown PROFILE $PROFILE"; exit 2;;
esac
spec=(); [ "$MTP" != 0 ] && spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":$MTP}")
mkdir -p "$HERE/cache"
docker run -d --name nemochonk --gpus "\"device=$GPU\"" --ipc host --shm-size 16g -p 127.0.0.1:$PORT:8000 \
  -e NEMO_CALIBRATE=0 -e OMP_NUM_THREADS=8 "${ENVS[@]}" \
  -v "$MODEL_DIR":/model:ro -v "$HERE/tuning":/tuning:ro -v "$HERE/cache":/root/.cache \
  -v "$HERE/nvfp4_routed_experts.py":/usr/local/lib/python3.12/dist-packages/vllm/models/mistral/mistral_large5/nvidia/nvfp4_routed_experts.py:ro \
  nemochonk-rtx:sm120 serve /model --host 0.0.0.0 --port 8000 --served-model-name nemochonk \
  --tokenizer-mode mistral --config-format mistral --load-format mistral \
  --reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice \
  --moe-backend $BACKEND --dtype bfloat16 --max-num-seqs $SEQS --max-model-len $CTX --gpu-memory-utilization $MEM \
  --mm-encoder-attn-backend TORCH_SDPA "${spec[@]}"
echo "started nemochonk ($PROFILE) on 127.0.0.1:$PORT. The first start compiles FlashInfer and Humming kernels (about 5 min): docker logs -f nemochonk"
