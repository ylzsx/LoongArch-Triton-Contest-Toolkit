# 计分器

按《赛题技术方案》的计分公式，把一次评测的原始结果算成初赛 100 分。

## 两步走

```bash
# 0) 先配置环境（CC / CXX / 路径等）
source ../env.sh

# 1) 跑评测，产出 score.py 需要的全部输入
#    第三个参数是扩展集声明列表；省略则跳过扩展集
./run_eval.sh <triton-cpu 源码树> <评测目录> [claim.txt]

# 2) 算分（--baseline 与 --claim 均为必填；空文件表示未声明扩展集）
python score.py --run <评测目录> \
                --baseline <official-native-baseline.tsv> \
                --claim <claim.txt> \
                --out <输出目录>
```

`official-native-baseline.tsv` 由 `../baseline/measure_native_baseline.py` 在本机测量生成
（只跑 PyTorch，不需要 Triton）。

`run_eval.sh` 会自动完成：基础集 1,944（一次 `pytest -n 4`，单项 300 s 超时只判该项失败）、
扩展集（**逐项**跑，每项硬限 300 s，单项超时只损失该项）、六个性能测试程序整跑（记录墙钟与产物），
并合并 junitxml、生成 `times.json`。

输出：终端摘要 + `<输出目录>/score.json` + `<输出目录>/score.md`。

## run_eval.sh 的产物

```
<评测目录>/
├── basic.xml  extended.xml      合并后的 junitxml
├── times.json                   三个性能测试程序的墙钟
├── wall.txt                     六个性能测试程序的原始墙钟与状态
├── extended.status.tsv          扩展集逐项：nodeid / 退出码 / 耗时
├── logs/                        各环节原始输出
├── caches/                      各环节 kernel 缓存（留存，供复核/复测）
└── summary.txt                  运行摘要
```

调试用环境变量：`LIMIT_BASIC=N`、`LIMIT_EXT=N` 只跑前 N 项；`SKIP_TUTORIALS=1` 跳过性能测试程序；
`CACHE_ROOT=<dir>` 可改缓存存放位置（默认 `<评测目录>/caches`）。

## 输入目录格式

```
<评测目录>/
├── basic.xml        基础集 1,944 项的 pytest junitxml
├── extended.xml     扩展集声明项的 pytest junitxml
├── times.json       三个性能测试程序的整跑墙钟（秒），未跑完写 null
└── logs/            六个性能测试程序的 stdout
    ├── 01-vector-add.log
    ├── 02-fused-softmax.log
    ├── 03-matrix-multiplication.log
    ├── 04-blocked-matmul.log
    ├── 05-layer-norm.log
    └── 06-matrix-vector-multiplication.log
```

手工生成方式（等价于 `run_eval.sh` 的内部步骤）：

```bash
# 1) 功能测试（环节级 timeout 作为硬约束；注意 nodeid 中含空格，用数组传参）
mapfile -t BASIC < <(grep -v '^\s*$' ../lists/basic.nodeids.txt)
timeout 20m python -m pytest "${BASIC[@]}" --device cpu -n 4 \
    --timeout=300 --timeout-method=signal --junitxml=basic.xml

# 2) 扩展集（声明制）：按声明清单顺序逐项执行，每项硬限 300 s；
#     每项单独生成 junitxml，最后合并为 extended.xml
mkdir -p parts
: > claim.txt   # 每行一个 nodeid，取自 ../lists/extended.nodeids.txt
i=0
while IFS= read -r id; do
  [ -z "$id" ] && continue
  timeout 300 python -m pytest "$id" --device cpu -q --tb=no -p no:randomly \
      --timeout=300 --timeout-method=signal --junitxml="parts/extended.$i.xml"
  i=$((i + 1))
done < claim.txt
python merge_junit.py extended.xml parts/extended.*.xml

# 3) 性能测试程序整跑：同时得到性能表与墙钟
#    绑核：每物理核取一个逻辑 CPU（3A6000 为 4 核 8 线程，如 0,2,4,6）
CORES=0,2,4,6
for t in 01-vector-add 02-fused-softmax 03-matrix-multiplication \
         04-blocked-matmul 05-layer-norm 06-matrix-vector-multiplication; do
  cache=$(mktemp -d); s=$(date +%s)
  TRITON_CACHE_DIR=$cache OMP_NUM_THREADS=4 taskset -c $CORES \
      python python/tutorials/cpu/$t.py > logs/$t.log 2>&1 || echo "$t 未通过"
  echo "$t $(( $(date +%s) - s ))" >> wall.txt
  rm -rf $cache
done
```

`times.json` 由 `wall.txt` 转写：`{"01": 1300, "02": 200.3, "05": null, ...}`；超时的性能测试程序写 `null`。

## 计分规则（与选手版一致）

| 分项 | 算法 |
|---|---|
| 门槛 | 基础集 1,944 项全部 `passed`，否则总分 0 |
| 扩展集 | `40 × passed / 98` |
| 性能 | `30 × clamp(S, 0, 1)`，`S` = 17 列 `G_j` 的算术平均 |
| 编译期 | `Σ 10 × clamp(T_ref / wall, 0, 1)`，三项为 02 / 05 / 01 |

细节：

- `G_j` = 该列各形状 `(本队吞吐 / native 吞吐)` 的几何平均；某形状缺失或为 0 → 该列 `G_j = 0`（仍占 17 列分母）
- native 优先用**冻结基线** `N_c`（稳定）；基线缺该程序时退回用日志里同一次运行的 native 列
- 01 / 02 / 05 若在 `times.json` 中超时或缺失，**其全部性能列与编译期项同时记 0**

如果算分结果与预期明显不符，先查输入：`basic.xml` 里的 nodeid 是否与清单逐条对应
（脚本会校验清单是否为路径形式）、`times.json` 是否漏项。

## 已知边界

- junitxml 的 `classname` 是点号形式，脚本会还原成 `python/test/.../file.py::name`；清单里若混入点号格式会直接报错
- 同一程序的所有列共用同一个 `N_c`（逐列 native 值不单独存），这是冻结基线只保留几何平均所决定的
- 脚本不负责执行测试，只负责算分
