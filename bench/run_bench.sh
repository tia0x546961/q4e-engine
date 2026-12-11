#!/usr/bin/env bash
# Usage: run_bench.sh <q4e-verify-binary> <tag> [reps] [extra env assignments...]
set -euo pipefail

BIN="${1:?binary}"; TAG="${2:?tag}"; REPS="${3:-2}"; shift 3 || true

ROOT=/mnt/data/ai-models/engine
# shellcheck disable=SC1091
source "${ROOT}/scripts/env.sh"
export TMPDIR="${ROOT}/build/tmp"
mkdir -p "${TMPDIR}"

restore_service() {
    echo "[bench] restoring q4e-qwen4.service ..." >&2
    systemctl --user start q4e-qwen4.service || true
    for _ in $(seq 1 90); do
        if curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1; then
            echo "[bench] service healthy again" >&2
            return 0
        fi
        sleep 1
    done
    echo "[bench] WARN: service did not become healthy in 90s" >&2
}

echo "[bench] stopping service for exclusive GPU ..." >&2
systemctl --user stop q4e-qwen4.service
trap restore_service EXIT
sleep 2

DFLASH_ARGS=()
if [[ "${Q4E_BENCH_AR:-0}" == "1" ]]; then
    DFLASH_ARGS+=(--no-mtp)
else
    DFLASH_ARGS+=(--dflash /mnt/data/ai-models/qwen4-35b-a3b/dflash2-incoai
                  --dflash-block 4 --dflash-min-p 0.45 --dflash-shortlist 40960 --dflash-adaptive)
fi

"${BIN}" \
    --pack "${ROOT}/packs/qwen4-35b-a3b-ud-iq4_xs" \
    --ctx 262144 --vram-kv 32768 --kv-q4 --hot-mb 5200 --threads 8 \
    --cold-skip-w 0.08 --lookup-max-t 9 --dynamic-hot \
    "${DFLASH_ARGS[@]}" \
    --lora /mnt/data/ai-models/qwen4-35b-a3b/lora/Qwen4-35B-A3B-Cyber-LoRA.gguf --lora-scale 1.0 \
    --bench "${Q4E_BENCH_SUITE:-${ROOT}/bench/suite.txt}" --bench-reps "${REPS}" \
    --bench-out "${ROOT}/bench/${TAG}.csv" \
    "$@" 2>&1 | tee "${ROOT}/bench/${TAG}.log"
