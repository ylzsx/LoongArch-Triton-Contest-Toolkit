# 参赛指南：面向 LoongArch 架构的 Triton 编译器 CPU 后端实现

2027 年全国大学生计算机系统能力大赛 · 编译系统设计赛
**面向 LoongArch 架构的 Triton 编译器 CPU 后端实现**

本仓库是选手**参赛指南**，提供环境配置、示例构建与测试脚本，帮助参赛队在龙芯 3A6000 平台上完成开发与自测。

## 源码与版本

| 组件 | 地址 / 版本 |
|---|---|
| triton-cpu | <https://github.com/ylzsx/triton-cpu/tree/triton-loongarch>（分支 `triton-loongarch`） |
| llvm-project | <https://github.com/llvm/llvm-project>（`2a2921e1ac39`） |
| 评测平台 | 龙芯 3A6000（4 物理核，LSX/LASX）/ AOSC |

## 环境要求

- 大赛统一提供的竞赛环境（系统环境、`libcpuinfo`、`libsleef`、PyTorch 等）；
- 运行 `env.sh` 设置 `CC` / `CXX` 等环境变量（须指向编译得到的 clang）。

## 目录结构

```
env.sh            环境变量配置
build-llvm.sh     llvm 构建脚本
build-triton.sh   triton-cpu 构建脚本
lists/            测试清单（basic / extended / sleef）
scripts/          测试与自测脚本
baseline/         pytorch cpu 基线测量工具
```

## 快速开始

```bash
# 1. 配置环境
source env.sh

# 2. 构建 llvm && triton-cpu
./build-llvm.sh
./build-triton.sh

# 3. 运行自测（示例：基础集）
cd <triton-cpu>
mapfile -t BASIC < <(grep -v '^\s*$' <本仓库>/lists/basic.nodeids.txt)   # nodeid 可能含空格，用数组传参
TRITON_CACHE_DIR=$(mktemp -d) OMP_NUM_THREADS=1 \
  python -m pytest "${BASIC[@]}" --device cpu -q -n 4
```

参数说明：

| 参数 / 环境变量 | 含义 |
|---|---|
| `TRITON_CACHE_DIR=$(mktemp -d)` | 使用全新缓存目录（冷编译），避免复用旧产物 |
| `OMP_NUM_THREADS=1` | 单个测试实例的线程数为 1（避免多个 worker 各自多开线程，导致总线程数超过物理核数） |
| `--device cpu` | 选择 CPU 后端 |
| `-q` | pytest 安静模式：只显示进度点和总结行 |
| `-n 4` | 基础集不关注性能，可 4 个测试同时并行跑；关注性能的扩展集需指定为 1（逐项串行执行） |

## 注意事项

- 评测使用组委会保存的测试快照与运行脚本；
- `python/test/`、`python/tutorials/` 下的测试不得修改；
- 其余规则（修改范围、允许与禁止事项、计分方式）见大赛技术方案。
