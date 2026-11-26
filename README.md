# QFA 对比测试使用说明

在 Ascend950 上对比原仓 C4、原仓 C8 和 FlashInfer C4。精度测试将 FlashInfer C4 的 Attention 和 LSE 与 CPU golden、原仓 C4 输出比较。性能测试在同一张 NPU 上用相同输入依次运行三种实现。

## 1. 准备环境

使用 Linux aarch64 和 Ascend950，准备 C/C++ 编译器、make、Git，以及支持 FP4/E8M0 的 PyTorch 和 TorchNPU。可使用 CANN 9.2.1、Python 3.12、PyTorch 2.10.0+cpu 和 `torch_npu` 2.10.0.post7 的组合。

先激活 Python 环境并加载 CANN。将示例路径改为测试机上的实际路径。后续步骤在同一个 Bash 终端执行。

```bash
cd /path/to/gqa-c4a4-test
source /path/to/CANN/set_env.sh

export TEST_ROOT="$PWD"
export QFA_WORK_ROOT="$(dirname "$TEST_ROOT")/qfa-work"
export QFA_PYTHON="$(command -v python3)"
export TORCH_EXTENSIONS_DIR="$QFA_WORK_ROOT/build/torch-extensions"

npu-smi info
"$QFA_PYTHON" -B -c 'import ssl, torch, torch_npu; print(ssl.OPENSSL_VERSION); print(torch.__version__, torch_npu.__version__); print(torch.npu.is_available(), torch.npu.device_count())'
```

## 2. 从 GitHub 拉取源码

```bash
mkdir -p "$QFA_WORK_ROOT/src"
export FLASHINFER_SRC="$QFA_WORK_ROOT/src/flashinfer-ascend"
export ORIGINAL_SRC="$QFA_WORK_ROOT/src/gqa-c4a4-kernel"

git clone --branch c4a4-gqa-kernel --single-branch \
  https://github.com/JustQJ/flashinfer-ascend.git "$FLASHINFER_SRC"
git clone --branch quant-flash-attn-c4a4-handwrite-softmaxfp32 --single-branch \
  https://github.com/JustQJ/gqa-c4a4-kernel.git "$ORIGINAL_SRC"

git -C "$FLASHINFER_SRC" submodule update --init 3rdparty/catlass
export FLASHINFER_CATLASS_ROOT="$FLASHINFER_SRC/3rdparty/catlass"
```

CATLASS 使用 FlashInfer 分支的子模块版本。测试机离线时，可以在联网机器上拉取两个源码目录并初始化子模块，再连同 Git 元数据和构建依赖一起复制到测试机。

## 3. 构建并安装算子包

```bash
"$QFA_PYTHON" -m pip install -r "$ORIGINAL_SRC/requirements.txt" \
  'setuptools>=61,<81' 'cmake>=3.20,<4' wheel ninja pybind11 'pytest>=8.3.2,<9'

set -o pipefail
bash "$TEST_ROOT/build_packages.sh" \
  "$ORIGINAL_SRC" "$FLASHINFER_SRC" "$QFA_WORK_ROOT/build" \
  2>&1 | tee "$QFA_WORK_ROOT/build.log" &&
  source "$QFA_WORK_ROOT/build/packages.env"
```

| 产物 | 位置与用途 |
| --- | --- |
| 原仓 CANN 算子包 | 安装到 `build/original/install_qfaaivpack`，供原 C4 和原 C8 共用。 |
| 原仓 Torch 扩展 | 安装到 `build/original/python_qfaaivpack`。第一次调用时编译 C++ 桥，缓存写入 `TORCH_EXTENSIONS_DIR`。 |
| FlashInfer QFA 和 metadata | 两个 Ascend950 AOT 包位于 `build/fi-packages`，ACLNN 桥位于 `build/fi-adapter`。测试脚本从 checkout 加载 FlashInfer 的 Python 接口。 |
| 测试环境变量 | `build/packages.env` 记录两个实现的安装路径和 Python 解释器。 |

以上位置相对于 `QFA_WORK_ROOT`。换到新终端后，重新激活同一个 Python 环境，加载 CANN，设置 `TORCH_EXTENSIONS_DIR`，再加载 `packages.env`。更换源码或 CANN 版本时使用新的构建目录。

离线安装 Python 依赖时可设置 `PIP_NO_INDEX=1` 和 `PIP_FIND_LINKS=/path/to/wheels`。原仓的 CANN 第三方依赖可提前下载，再用 `QFA_DEPS_DIR` 指向对应目录。

## 4. 跑精度测试

先生成原仓 C4 的输入、CPU golden 和 NPU 输出，再运行 FlashInfer C4 的 ACLGraph 精度测试。根据 `npu-smi info` 修改设备编号。`ACCURACY_DEVICES` 中的三个设备依次对应 `PA_NZ`、`PA_BNBD`、`PA_BBND`。

```bash
export RUN_DIR="$QFA_WORK_ROOT/results/aclgraph"

REFERENCE_DEVICE=0 bash "$TEST_ROOT/run_validation.sh" reference "$RUN_DIR" &&
ACCURACY_MODE=graph ACCURACY_DEVICES='0 1 2' \
  bash "$TEST_ROOT/run_validation.sh" accuracy "$RUN_DIR"
```

精度测试覆盖 `document small`、`bench16k` 和 `qwen3_8b`，三种布局合计 696 例，统一使用 `quant_schema=2`。两种模式均按精度阈值将 Attention 和 LSE 与 CPU golden、原仓 C4 比较。ACLGraph 模式还要求与原仓 C4 的同输入输出逐元素相等。基线缓存在 `build/original/cache_reuse` 和 `build/original/qacc/cache_reuse`。要测试 eager 执行，可将 `ACCURACY_MODE` 设为 `eager`。

## 5. 跑性能测试

选一张空闲 NPU，让三个实现依次运行。默认覆盖 `bench16k` 和 `qwen3_8b` 的全部性能用例及三种 KV 布局，共 108 组对比。

```bash
PERF_MODE=graph PERF_DEVICE=3 \
  bash "$TEST_ROOT/run_validation.sh" performance "$RUN_DIR"
```

ACLGraph 模式按五轮 replay 的中位数汇报单次算子延迟，每轮包含 20 次主算子调用。输入准备、metadata 生成和图捕获在计时区间外。要测试 eager 性能，可将 `PERF_MODE` 设为 `eager`。测试不同模式时使用不同的结果目录。

仅运行长序列时，使用单独的结果目录。

```bash
PERF_LONG_SEQUENCES_ONLY=1 PERF_MODE=graph PERF_DEVICE=3 \
  bash "$TEST_ROOT/run_validation.sh" performance "$QFA_WORK_ROOT/results/aclgraph-long"
```

中断后可设置 `RESUME_PERFORMANCE=1`，使用相同的结果目录、NPU、算子包和计时配置补跑。

## 6. 查看结果

| 路径 | 内容 |
| --- | --- |
| `$RUN_DIR/reference/` | 原仓 C4 基线测试日志和 JUnit XML。 |
| `$RUN_DIR/accuracy/` | FlashInfer C4 精度测试日志、JUnit XML 和逐例记录。 |
| `$RUN_DIR/performance/` | 各测试集和布局的 `comparison.csv`、`summary.json` 及逐例记录。 |
| `$RUN_DIR/performance_comparison.csv` | 按 KV 布局分组的三实现汇总表。 |

`c4_us`、`c8_us` 和 `flashinfer_c4_us` 的单位都是微秒。`c8_over_flashinfer_c4 = c8_us / flashinfer_c4_us`，大于 1 表示 FlashInfer C4 的延迟更低。
