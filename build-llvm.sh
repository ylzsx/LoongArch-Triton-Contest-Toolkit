#!/bin/bash

# Build and install llvm-project. BOOTSTRAP_CC/CXX only build LLVM itself;
# they are not the final clang used for JIT linking.

: "${LLVM_PROJECT_DIR:?run 'source env.sh' first}"
: "${LLVM_INSTALL_DIR:?run 'source env.sh' first}"

BUILD_DIR="$LLVM_PROJECT_DIR/build"
NPROC=${MAX_JOBS:-$(nproc)}
BOOTSTRAP_CC=${BOOTSTRAP_CC:-gcc}
BOOTSTRAP_CXX=${BOOTSTRAP_CXX:-g++}

cmake -G Ninja -S "$LLVM_PROJECT_DIR/llvm" -B "$BUILD_DIR" \
  -DCMAKE_BUILD_TYPE=Release \
  -DLLVM_ENABLE_ASSERTIONS=ON \
  -DCMAKE_INSTALL_PREFIX="$LLVM_INSTALL_DIR" \
  -DCMAKE_C_COMPILER="$BOOTSTRAP_CC" \
  -DCMAKE_CXX_COMPILER="$BOOTSTRAP_CXX" \
  -DLLVM_PARALLEL_LINK_JOBS="$NPROC" \
  -DLLVM_TARGETS_TO_BUILD=LoongArch \
  -DLLVM_ENABLE_PROJECTS="mlir;llvm;lld;clang" \
  -DLLVM_ENABLE_RUNTIMES="libunwind;compiler-rt;openmp" \
  -DCLANG_DEFAULT_RTLIB=compiler-rt \
  -DCLANG_DEFAULT_UNWINDLIB=libunwind \
  -DLLVM_ENABLE_RTTI=ON \
  -DLLVM_BUILD_LLVM_DYLIB=ON \
  -DLLVM_LINK_LLVM_DYLIB=ON \
  -DLLVM_ENABLE_FFI=ON \
  -DLLVM_ENABLE_ZLIB=ON

cmake --build "$BUILD_DIR"
cmake --install "$BUILD_DIR"
