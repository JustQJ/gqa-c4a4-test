# Ascend950 上的 QFA 精度与性能测试

**目录结构**

```text
gqa-c4a4-test/
├── README.md                  # 安装、精度和性能测试说明
├── build_packages.sh          # 构建 C4 和 C8 算子包
├── run_accuracy.sh            # 生成参考数据并校验 C4 精度
├── run_performance.sh         # 同卡测量 C8 和 C4，汇总逐例延迟
├── run_validation.sh          # 兼容旧命令，转发到上述两个脚本
├── qfa_mxfp4_test/            # pytest 用例和参数集
│   ├── common/                # CPU golden、计时和结果汇总
│   ├── test_quant_flash_attn_func_rdv.py
│   └── test_quant_flash_attn_perf_rdv.py
└── results/                   # 历史测试结果，本次输出写入 $RUN_DIR
```

## 1. 安装代码

在 Linux aarch64 的 Ascend950 容器中，从本仓库根目录 `gqa-c4a4-test/` 开始，在同一个 Bash 终端执行以下命令。测试环境使用 CANN 9.2.1、Python 3.12、PyTorch 2.10.0、torch_npu 2.10.0.post7 和 Ascend Triton。若容器内的 Python 缺少 SSL 模块，先准备 CPython 3.12 / Linux aarch64 的离线 wheel 目录。除环境缺少的包（本次为 `ml-dtypes`）外，目录里也要有 CANN 隔离构建使用的 `setuptools` 和 `wheel`。设置 `PIP_NO_INDEX=1` 和 `PIP_FIND_LINKS=/实际的/wheel目录` 后再安装。

| 实现 | 源码版本 | 测试配置 |
| --- | --- | --- |
| C4 | FlashInfer Ascend `133bd3891`（本次 `nd-op` 的起点） | MXFP4 Q/K/V，`quant_mode=5`，`quant_schema=2` |
| C8 | CANN ops-transformer `f6471381e` | MXFP8 Q/K/V，`quant_mode=1`，`p_scale=448` |

```bash
set -eo pipefail
source /usr/local/Ascend/cann/set_env.sh
export TEST_ROOT="$(pwd -P)"
export QFA_WORK_ROOT="$(mktemp -d "$(dirname "$TEST_ROOT")/qfa-c8-c4.XXXXXX")"
export RUN_DIR="$QFA_WORK_ROOT/results/aclgraph"
export QFA_PYTHON="$(command -v python3)"

git clone --branch master https://gitcode.com/cann/ops-transformer.git "$QFA_WORK_ROOT/ops-transformer"
git -C "$QFA_WORK_ROOT/ops-transformer" checkout --detach f6471381ee97e3759ae13a7953bb00de4adcc7fc
git clone --branch main https://github.com/xuanyuandy/flashinfer-ascend.git "$QFA_WORK_ROOT/flashinfer-ascend"
git -C "$QFA_WORK_ROOT/flashinfer-ascend" checkout --detach 133bd3891f6d24ee59564383d4441d1956ceb631
git -C "$QFA_WORK_ROOT/flashinfer-ascend" submodule update --init 3rdparty/catlass

export FLASHINFER_CATLASS_ROOT="$QFA_WORK_ROOT/flashinfer-ascend/3rdparty/catlass"
export TORCH_EXTENSIONS_DIR="$QFA_WORK_ROOT/build/torch-extensions"
"$QFA_PYTHON" -m pip install -r "$QFA_WORK_ROOT/ops-transformer/requirements.txt" \
  'setuptools>=61,<81' 'cmake>=3.20' wheel ninja pybind11 'pytest>=8.3.2,<9'
bash "$TEST_ROOT/build_packages.sh" \
  "$QFA_WORK_ROOT/ops-transformer" "$QFA_WORK_ROOT/flashinfer-ascend" "$QFA_WORK_ROOT/build"
source "$QFA_WORK_ROOT/build/packages.env"
```

构建脚本会安装 C8 扩展 `cann_ops_transformer_qfac8`，生成 FlashInfer C4 的 attention、metadata 和 ACLNN 桥。后面的测试通过 `packages.env` 加载本次构建产物。[构建脚本](build_packages.sh)

## 2. 测试精度

**FlashInfer C4 的数值精度以 CPU golden 为基准。** `reference` 生成输入、计算 CPU golden，并保存同输入的 C4 eager 输出。`accuracy` 运行 ACLGraph，对 Attention 和启用的 LSE 检查 CPU 误差阈值，同时要求图输出与 eager 输出逐元素相等。

完整测试的参考缓存在本次验证中占用约 188 GiB。先用 `df -h "$QFA_WORK_ROOT"` 确认磁盘空间，再运行 `npu-smi info` 查看可用 HBM，按实际情况替换示例卡号。下面先用卡 0 生成参考数据，再用卡 0、1、2 并行测试 `PA_NZ`、`PA_BNBD`、`PA_BBND`。

```bash
npu-smi info
REFERENCE_DEVICE=0 ACCURACY_MODE=graph ACCURACY_DEVICES='0 1 2' \
  bash "$TEST_ROOT/run_accuracy.sh" "$RUN_DIR"
```

已有同一构建、同一输入的参考缓存时，可在精度命令末尾追加 `accuracy`，复用 `$RUN_DIR/reference/`。

精度覆盖 `document`（small）、`bench16k` 和 `qwen3_8b`，三种 KV 布局合计 696 例。每组的通过数和失败用例可在 `$RUN_DIR/accuracy/<测试集>_<布局>/pytest.log` 或同目录的 `junit.xml` 查看。

## 3. C4 和 C8 对比性能

性能后端为 `c8`（ops-transformer）和 `flashinfer_c4`（FlashInfer）。正式对比优先选空卡；验证流程也可选剩余 HBM 足够的共享卡。将下面的 `4` 换成实际卡号。共享卡的延迟会受其他进程影响。脚本在同一张卡上依次运行 C8 和 C4，两路共用同一份输入和页表，C8 的输入由相同的 FP4 数据精确展开为 FP8。

```bash
export PERF_DEVICE=4
PERF_MODE=graph RESUME_PERFORMANCE=1 \
  bash "$TEST_ROOT/run_performance.sh" "$RUN_DIR"
```

| 用例集 | Q 头 / KV 头 | head_dim | 用例数 | 三种 KV 布局合计 |
| --- | --- | ---: | ---: | ---: |
| [bench16k](qfa_mxfp4_test/quant_flash_attn_paramset_bench16k.py) | 16 / 2 | 256 | 16 | 48 组 |
| [Qwen3-8B](qfa_mxfp4_test/quant_flash_attn_paramset_qwen3_8b.py) | 32 / 8 | 128 | 20 | 60 组 |

每组预热 3 次，ACLGraph 每轮 replay 执行 20 次 attention 主算子，取 5 轮平均单次耗时的中位数。输入准备、metadata 生成和图捕获均在计时区间外。本次从约 29 GiB 可用 HBM 开始完成全部用例，PyTorch 的分配峰值为 C8 20.03 GiB、C4 8.90 GiB。中断后，在相同卡、相同构建和结果目录下重新执行上述命令即可续跑。

全部 **108 组**完成后，逐例结果保存在 `$RUN_DIR/performance_comparison.csv`。`c8_us` 和 `flashinfer_c4_us` 是两路延迟，单位为微秒。`c8_over_flashinfer_c4 = c8_us / flashinfer_c4_us`，大于 1 表示 C4 更快，小于 1 表示 C8 更快。
