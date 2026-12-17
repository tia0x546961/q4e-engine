#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$(readlink -f "${BASH_SOURCE[0]}")")" && pwd)"
ENGINE_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"

# Load CUDA 13.2 runtime libs
# shellcheck disable=SC1091
source "${ENGINE_DIR}/scripts/env.sh"

# Available packs (override via Q4E_PACK=...):
#   - packs/qwen4-35b-a3b-hybrid-shexp-r8 (DEFAULT: 1st-gen BF16->NVFP4 head + 40L SharedExp NVFP4 + Q8_0 routers + Q6_K QSA/DeltaNet/HC + FP32 LoRA, PASS KL 0.0365 / Top-1 94.75%, 3278 DF / 3419 AR hot slots)
#   - packs/qwen4-35b-a3b-mixed-q6-r8     (opt-in ultra-conservative: mixed-q6 + Q8_0 routers, PASS KL 0.0316 / Top-1 96.12%, +38 hot slots)
#   - packs/qwen4-35b-a3b-mixed-q6        (opt-in legacy default: native BF16->NVFP4 head + Q6_K dense + pre-fused FP32 LoRA, PASS KL 0.0364)
#   - packs/qwen4-35b-a3b-ud-iq4_xs       (opt-in strict-lossless KL 0.022)
#   - packs/qwen4-35b-a3b-mixed-q5        (opt-in: native BF16->NVFP4 head + Q5_K/Q6_K dense + pre-fused FP32 LoRA)
#   - packs/qwen4-35b-a3b-nvfp4-head      (opt-in: NVFP4 output.weight only)
#   - packs/qwen4-35b-a3b-nvfp4-dense     (opt-in: NVFP4 40-layer dense)
# Runtime env overrides:
#   - Q4E_VHEAD_1BIT=1 (DEFAULT: Blackwell INT8-TC 1-bit vproxy two-stage LM head; cuts lm_head ~906 -> ~280 us flat across M=1..12)
#   - Q4E_HEAD_HOST=1 (DEFAULT: keep full output.weight in pinned host RAM, VRAM holds only 76.7 MiB 1-bit vproxy -> +122 hot expert slots)
#   - Q4E_ELASTIC_KV=1 (DEFAULT: 4096-tok chunked KV pool; lends idle 4K KV chunks as Tier-C hot expert slots -> +207 slots, auto-reclaims on growth)
#   - Q4E_GDN_FUSED=1 (DEFAULT: fused DeltaNet conv+L2+g/beta & single-wave 64-reg uint2-BF16 rec+gated-RMSNorm+Q8_1)
#   - Q4E_DEFERRED_COMMIT=1 (DEFAULT: read-only DeltaNet/Conv during verify + single 0.19 ms all-layer commit kernel; frees 80 MB VRAM = +45 hot slots and eliminates ALL 40-layer replays for M=1..12)
#   - Q4E_ROUTER_Q8=1 (DEFAULT: Q8_0 router GEMV, 3.76x less router BW; 0 extra VRAM if in-place or -59 MiB VRAM with *-r8 pack)
#   - Q4E_LORA_FUSE_DOWN=1 (DEFAULT: zero-atomic fused rank-2 MoE LoRA inside down_accum for M=1..12)
#   - Q4E_MOE_FUSED_Q8=1 (DEFAULT: SMEM-staged single-pass t0+=8 fused multi-expert Gate+Up+SwiGLU+Q8_1 for M>=2; saves 40 quantize launches/step)
#   - Q4E_SFX_HYBRID=1 (DEFAULT: online-EMA-gated DFlash2 + SamLookup hybrid relay stitching & long suffix window up to M_ver=12)
#   - Q4E_DEC_TC=1, Q4E_DEC_TC_MIN_M=5 (DEFAULT: Blackwell INT8-TC Q6_K/Q5_K/Q8_0 decode linears for M=5..15)
#   - Q4E_NVFP4_TC=1 (DEFAULT: Blackwell native E2M1/E4M3->F16x2 m16n8k16 TC linear & fused gate_up_silu for M=2..15, accelerates DFlash2 & 40L SharedExp)
#   - Q4E_DF_SHORT_TC=1 (DEFAULT: coalesced 4-block Q4_0 INT8-TC shortlist + warp-bitonic Top-32 for gamma>=3)
#   - Q4E_PDL=1 (DEFAULT: Blackwell Programmatic Dependent Launch griddepcontrol across decode kernels)
#   - Q4E_VRAM_KV=65536 (DEFAULT: zero PCIe KV spill up to 64K + FP16 prefill borrow; override e.g. 32768 or 98304)
#   - Q4E_VRAM_RESERVE_MB=240 (DEFAULT: 240 MiB safety reserve -> reclaims ~200 MiB = +126 hot slots vs legacy 440 MiB; keeps >=220 MiB floor)
#   - Q4E_CKPT_SLOTS=3 (legacy fallback when Q4E_DEFERRED_COMMIT=0)
#   - Q4E_DFLASH_COST_SCHED=1 (DEFAULT: throughput-driven adaptive B=3..5; opt-in Q4E_DFLASH_ALLOW_AR=1 enables B=2 & M=1 AR fallback; 0 = legacy B=3..4)
#   - Q4E_DFLASH_MAX_B=5 (DEFAULT when cost sched on: unlocks B=5 probing with cold-cliff hysteresis)
#   - Q4E_CRIT_HOT=1 (DEFAULT: HybriMoE per-layer CPU critical-path-aware hot cache promotion/rebalance; 0 = legacy uniform)
#   - Q4E_PCIE_MIN_M=7 (DEFAULT: PCIe-share cold peeling min batch M; override 3 or 4 for A/B)
#   - Q4E_XLAYER_PF=1 (opt-in low-power DFlash-only scalar L3 cold-expert prefetch; default off)
#   - Q4E_TIER_A_DEDUP=1 (opt-in for low-RAM hosts: freeze Tier-A in VRAM to save ~3.6-3.9 GiB DDR5; default full 16.25 GiB pinned RAM mirror for max dynamic-hot hit rate)
PACK_DIR="${Q4E_PACK:-${ENGINE_DIR}/packs/qwen4-35b-a3b-hybrid-shexp-r8}"
HOST="${Q4E_HOST:-127.0.0.1}"
PORT="${Q4E_PORT:-8080}"
CTX="${Q4E_CTX:-262144}"
VRAM_KV="${Q4E_VRAM_KV:-65536}"
KV_FLAG="${Q4E_KV_FLAG:---kv-q4}"
HOT_MB="${Q4E_HOT_MB:-5600}"
THREADS="${Q4E_THREADS:-8}"
MTP_K="${Q4E_MTP_K:-2}"
MTP_MIN_P="${Q4E_MTP_MIN_P:-0.55}"
DFLASH_DIR="${Q4E_DFLASH-/mnt/data/ai-models/qwen4-35b-a3b/dflash2-incoai}"
DFLASH_BLOCK="${Q4E_DFLASH_BLOCK:-4}"
DFLASH_MIN_P="${Q4E_DFLASH_MIN_P:-0.45}"
DFLASH_SHORTLIST="${Q4E_DFLASH_SHORTLIST:-40960}"
COLD_SKIP_W="${Q4E_COLD_SKIP_W:-0.08}"
LOOKUP_MAX_T="${Q4E_LOOKUP_MAX_T:-12}"
CACHE_MB="${Q4E_CACHE_MB:-1024}"
CACHE_DIR="${Q4E_CACHE_DIR:-${ENGINE_DIR}/cache}"
LORA_PATH="${Q4E_LORA-/mnt/data/ai-models/qwen4-35b-a3b/lora/Qwen4-35B-A3B-Cyber-LoRA.gguf}"
LORA_SCALE="${Q4E_LORA_SCALE:-1.0}"

EXTRA_ARGS=()
if [[ -n "${DFLASH_DIR}" && -d "${DFLASH_DIR}" ]]; then
    EXTRA_ARGS+=(--dflash "${DFLASH_DIR}" --dflash-block "${DFLASH_BLOCK}" --dflash-min-p "${DFLASH_MIN_P}" --dflash-shortlist "${DFLASH_SHORTLIST}")
else
    EXTRA_ARGS+=(--mtp-k "${MTP_K}" --mtp-min-p "${MTP_MIN_P}")
fi
if [[ -n "${LORA_PATH}" && -f "${LORA_PATH}" ]]; then
    EXTRA_ARGS+=(--lora "${LORA_PATH}" --lora-scale "${LORA_SCALE}")
fi

exec "${ENGINE_DIR}/build/q4e-server" \
    --pack "${PACK_DIR}" \
    --host "${HOST}" \
    --port "${PORT}" \
    --ctx "${CTX}" \
    --vram-kv "${VRAM_KV}" \
    "${KV_FLAG}" \
    --hot-mb "${HOT_MB}" \
    --threads "${THREADS}" \
    --lookup-max-t "${LOOKUP_MAX_T}" \
    --cold-skip-w "${COLD_SKIP_W}" \
    --dflash-adaptive \
    --dynamic-hot \
    --cache-mb "${CACHE_MB}" \
    --cache-dir "${CACHE_DIR}" \
    "${EXTRA_ARGS[@]}" \
    "$@"
