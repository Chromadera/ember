#!/usr/bin/env bash
# bench.sh — Reproducible localhost BetterBench suite for Ember (RDNA 3 / 3.5 / 4).
#
# Usage:
#   MODEL=/path/to/model.gguf ./scripts/bench.sh
#   MODEL=/path/to/model.gguf DFLASH2=/path/to/Qwen4-35B-A3B-DFlash2-FITQ-6.00bpw ./scripts/bench.sh
#   MODEL=/path/to/model.gguf VRAM_CAP_GIB=16 ./scripts/bench.sh
#
# Environment variables:
#   BUILD_DIR       CMake build directory (default: build)
#   MODEL           Required path to target .gguf / .fitq / directory
#   DFLASH2         Optional DFlash2 path (directory or .fitq)
#   DFLASH2_RAM     1 = pass --dflash2-codebooks-ram (default: 1)
#   MTP_MODEL       Optional standalone MTP GGUF path (sets --mtp)
#   MTP_BUILTIN     1 = pass --mtp for GGUFs with embedded MTP head (default: 0)
#   MMPROJ          Optional multimodal vision GGUF
#   KV_TYPE         bf16 | q8 | nvfp4 (default: nvfp4)
#   CTX             Shared KV context length (default: 266240)
#   SLOTS           Concurrent slots (default: 4)
#   PREFILL_CHUNK   Prefill chunk size (default: 2048)
#   VRAM_CAP_GIB    Optional --vram-cap-gib limit (e.g. 16)
#   PASSES          BetterBench passes per category (default: 5)
#   CONC_REQUESTS   Requests per concurrency level (default: 48)
#   PORT            Server port (default: 17777)
#   OUT_PREFIX      Output path prefix without extension (default: /tmp/ember_betterbench)

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

BUILD_DIR="${BUILD_DIR:-${ROOT_DIR}/build}"
SERVER="${SERVER:-${BUILD_DIR}/ember-server}"
BB="${BB:-betterbench}"

MODEL="${MODEL:?Set MODEL=/path/to/model.gguf (or .fitq)}"
DFLASH2="${DFLASH2:-}"
DFLASH2_RAM="${DFLASH2_RAM:-1}"
MTP_MODEL="${MTP_MODEL:-}"
MTP_BUILTIN="${MTP_BUILTIN:-0}"
MMPROJ="${MMPROJ:-}"
KV_TYPE="${KV_TYPE:-nvfp4}"
CTX="${CTX:-266240}"
SLOTS="${SLOTS:-4}"
PREFILL_CHUNK="${PREFILL_CHUNK:-2048}"
VRAM_CAP_GIB="${VRAM_CAP_GIB:-}"
PASSES="${PASSES:-5}"
CONC_REQUESTS="${CONC_REQUESTS:-48}"
PORT="${PORT:-17777}"
OUT_PREFIX="${OUT_PREFIX:-/tmp/ember_betterbench}"

if [[ ! -x "$SERVER" ]]; then
  echo "error: ember-server not found at $SERVER (build first or set BUILD_DIR=...)" >&2
  exit 1
fi
if ! command -v "$BB" >/dev/null 2>&1; then
  echo "error: '$BB' not found in PATH (pip install betterbench)" >&2
  exit 1
fi

CFG="/tmp/ember_bb_cfg_${PORT}.json"
SRV_LOG="/tmp/ember_bb_srv_${PORT}.log"

cat > "$CFG" <<JSON
{
  "warmup": 1,
  "runs_per_category": ${PASSES},
  "concurrency_levels": [1, 2, 4, 8],
  "concurrency_requests": ${CONC_REQUESTS},
  "prefill_depths": [2000, 8000, 16000, 32000, 64000, 131072, 256000],
  "prefill_warmup": 1,
  "prefill_runs": 3,
  "prefill_max_tokens": 16,
  "prefill_ctx_margin": 512,
  "timeout_s": 900.0
}
JSON

ARGS=(
  --model "$MODEL"
  --kv-type "$KV_TYPE"
  --max-ctx "$CTX"
  --prefill-chunk "$PREFILL_CHUNK"
  --slots "$SLOTS"
  --host 127.0.0.1
  --port "$PORT"
  --model-alias ember-bench
)

if [[ -n "$DFLASH2" ]]; then
  ARGS+=(--dflash2 "$DFLASH2")
  [[ "$DFLASH2_RAM" == "1" ]] && ARGS+=(--dflash2-codebooks-ram)
elif [[ -n "$MTP_MODEL" ]]; then
  ARGS+=(--mtp --mtp-model "$MTP_MODEL" --mtp-draft 3)
elif [[ "$MTP_BUILTIN" == "1" ]]; then
  ARGS+=(--mtp --mtp-draft 3)
fi

[[ -n "$MMPROJ" ]] && ARGS+=(--mmproj "$MMPROJ")
[[ -n "$VRAM_CAP_GIB" ]] && ARGS+=(--vram-cap-gib "$VRAM_CAP_GIB")

SRV_PID=""
cleanup() {
  if [[ -n "${SRV_PID:-}" ]] && kill -0 "$SRV_PID" 2>/dev/null; then
    kill "$SRV_PID" 2>/dev/null || true
    wait "$SRV_PID" 2>/dev/null || true
  fi
}
trap cleanup EXIT

mkdir -p "$(dirname "$OUT_PREFIX")"
"$SERVER" "${ARGS[@]}" > "$SRV_LOG" 2>&1 &
SRV_PID=$!

READY=0
for i in $(seq 1 90); do
  if ! kill -0 "$SRV_PID" 2>/dev/null; then
    echo "error: ember-server exited early; tail of $SRV_LOG:" >&2
    tail -n 30 "$SRV_LOG" >&2
    exit 1
  fi
  if curl -fsS "http://127.0.0.1:${PORT}/health" >/dev/null 2>&1; then
    echo "Server ready (${i}s)"
    READY=1
    break
  fi
  sleep 1
done

if [ "$READY" != "1" ]; then
  echo "error: ember-server did not become healthy within 90s; tail of $SRV_LOG:" >&2
  tail -n 30 "$SRV_LOG" >&2
  exit 1
fi

"$BB" run \
  --no-update-check \
  --endpoint "http://127.0.0.1:${PORT}/v1" \
  --model ember-bench \
  --config "$CFG" \
  --greedy \
  --max-model-len "$CTX" \
  --out "${OUT_PREFIX}.json" \
  --html-out "${OUT_PREFIX}.html"
