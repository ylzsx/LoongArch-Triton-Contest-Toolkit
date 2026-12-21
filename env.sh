#!/bin/bash
# Environment setup. Usage: source env.sh
#
# Default paths can be overridden via environment variables:
#   LLVM_PROJECT_DIR  llvm-project source tree (default: $HOME/llvm-project)
#   LLVM_INSTALL_DIR  llvm install prefix (default: $LLVM_PROJECT_DIR/install)
#   TRITON_DIR        triton-cpu source tree (default: $HOME/triton-cpu)

export LLVM_PROJECT_DIR=${LLVM_PROJECT_DIR:-$HOME/llvm-project}
export LLVM_INSTALL_DIR=${LLVM_INSTALL_DIR:-$LLVM_PROJECT_DIR/install}
export TRITON_DIR=${TRITON_DIR:-$HOME/triton-cpu}

# Read by the triton-cpu build (pip install -e .)
export LLVM_BUILD_DIR=$LLVM_INSTALL_DIR
export LLVM_SYSPATH=$LLVM_INSTALL_DIR
export LLVM_INCLUDE_DIRS=$LLVM_INSTALL_DIR/include
export LLVM_LIBRARY_DIR=$LLVM_INSTALL_DIR/lib

export PATH=$LLVM_INSTALL_DIR/bin:$PATH
export CC=$LLVM_INSTALL_DIR/bin/clang
export CXX=$LLVM_INSTALL_DIR/bin/clang++

export TRITON_DEFAULT_BACKEND=cpu
