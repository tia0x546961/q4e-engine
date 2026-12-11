#!/usr/bin/env bash
# Usage: debug_once.sh <outlog>
set -uo pipefail
ROOT=/mnt/data/ai-models/engine
source "${ROOT}/scripts/env.sh"
export TMPDIR="${ROOT}/build/tmp"

restore() {
    echo "[debug] restoring service" >&2
    systemctl --user start q4e-qwen4.service || true
    for _ in $(seq 1 90); do
        curl -sf -m 2 http://127.0.0.1:8080/health >/dev/null 2>&1 && return 0
        sleep 1
    done
}
systemctl --user stop q4e-qwen4.service
trap restore EXIT
sleep 2

OUT="${1:-${ROOT}/bench/gdb.log}"
gdb -batch \
    -ex "set pagination off" \
    -ex "set environment Q4E_XLAYER_PF 1" \
    -ex "set environment Q4E_XLAYER_PF_SRC mixed" \
    -ex "run" \
    -ex "info registers rsi rdx r8 r12 rbx r9 rdi rcx" \
    -ex "x/6i \$pc-12" \
    -ex "thread apply all bt" \
    --args "${ROOT}/build/q4e-verify" \
    --pack "${ROOT}/packs/qwen4-35b-a3b-ud-iq4_xs" \
    --ctx 262144 --vram-kv 32768 --kv-q4 --hot-mb 5200 --threads 8 \
    --cold-skip-w 0.08 --lookup-max-t 9 --dynamic-hot \
    --dflash /mnt/data/ai-models/qwen4-35b-a3b/dflash2-incoai \
    --dflash-block 4 --dflash-min-p 0.45 --dflash-shortlist 40960 --dflash-adaptive \
    --lora /mnt/data/ai-models/qwen4-35b-a3b/lora/Qwen4-35B-A3B-Cyber-LoRA.gguf --lora-scale 1.0 \
    --bench "${ROOT}/bench/suite_quick.txt" --bench-reps 1 \
    > "${OUT}" 2>&1
echo "[debug] rc=$? log=${OUT}" >&2
