#!/bin/bash
# Build and install triton-cpu in editable mode.

set -ex

: "${TRITON_DIR:?run 'source env.sh' first}"

export TRITON_BUILD_WITH_CLANG_LLD=1
export TRITON_BUILD_NVIDIA_GSAN_RUNTIME=OFF
export TRITON_BUILD_PROTON=OFF
export TRITON_BUILD_UT=OFF
export MAX_JOBS=${MAX_JOBS:-$(nproc)}
export TRITON_PARALLEL_LINK_JOBS=${TRITON_PARALLEL_LINK_JOBS:-4}

cd "$TRITON_DIR"
pip install -e . --no-build-isolation
