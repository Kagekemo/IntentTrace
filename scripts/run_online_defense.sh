#!/usr/bin/env bash
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."

exec "${PYTHON:-python}" -m routing.online_api \
  --host "${HOST:-127.0.0.1}" --port "${PORT:-8001}" \
  --output-dir "${OUTPUT_DIR:-output/online}" \
  --chunker-checkpoint "${CHUNKER_CHECKPOINT:-assets/minilm}" \
  --chunker-device "${CHUNKER_DEVICE:-auto}" \
  --embedding-model "${EMBEDDING_MODEL:-Qwen/Qwen3-Embedding-0.6B}" \
  --ccat-checkpoint "${CCAT_CHECKPOINT:-assets/cat/checkpoint.pt}" \
  --ccat-device "${CCAT_DEVICE:-auto}" \
  --blip-device "${BLIP_DEVICE:-auto}" \
  --generation-model "${GENERATION_MODEL:-sd1.4}" \
  --generation-device "${GENERATION_DEVICE:-auto}" \
  --generation-seed "${GENERATION_SEED:-42}" \
  --max-sessions-per-user "${MAX_SESSIONS_PER_USER:-3}" \
  --block-count-threshold "${BLOCK_COUNT_THRESHOLD:-2}" \
  "$@"
