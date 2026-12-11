#!/usr/bin/env bash
export Q4E_ROOT="/mnt/data/ai-models/engine"
export CUDA_HOME="${Q4E_ROOT}/.toolchain/cuda-13.2"
export PATH="${CUDA_HOME}/bin:${Q4E_ROOT}/.toolchain/venv/bin:${PATH}"
export LD_LIBRARY_PATH="${CUDA_HOME}/lib64:${LD_LIBRARY_PATH:-}"
