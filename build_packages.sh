#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
    printf 'Usage: bash build_packages.sh OPS_TRANSFORMER_SOURCE FLASHINFER_SOURCE BUILD_DIR\n' >&2
    exit 2
fi

: "${ASCEND_HOME_PATH:?Source the CANN set_env.sh first}"
: "${FLASHINFER_CATLASS_ROOT:?Set the path to the pinned CATLASS checkout}"
ops_source=$(cd "$1" && pwd)
flashinfer_source=$(cd "$2" && pwd)
mkdir -p "$3"
build=$(cd "$3" && pwd)
python=$(command -v "${QFA_PYTHON:-python3}")
c8="$build/ops-transformer-c8"
deps=${QFA_DEPS_DIR:-"$build/deps"}
mkdir -p "$deps" "$build/tmp" "$c8/install"
deps=$(cd "$deps" && pwd)
export TMPDIR="$build/tmp"

if [[ -z ${QFA_DEPS_DIR:-} ]]; then
    (cd "$ops_source" && bash scripts/download_3rd_party.sh --cann_3rd_lib_path="$deps")
fi

cmake -S "$ops_source" -B "$c8/cann-build" \
    -DCANN_3RD_LIB_PATH="$deps" -DBUILD_OPEN_PROJECT=ON \
    -DASCEND_COMPUTE_UNIT=ascend950 \
    '-DASCEND_OP_NAME=quant_flash_attn;quant_flash_attn_metadata' \
    -DVENDOR_NAME=qfac8 -DENABLE_BUILT_IN=OFF \
    -DENABLE_OPS_HOST=ON -DENABLE_OPS_KERNEL=ON -DENABLE_BUILD_PKG=ON \
    -DENABLE_TILING_SINK=OFF -DCUSTOM_ASCEND_CANN_PACKAGE_PATH="$ASCEND_HOME_PATH" \
    '-DKERNEL_TEMPLATE_INPUT=InOutLayoutType=2,HasVTail=false'
cmake --build "$c8/cann-build" --target package -j "${QFA_BUILD_JOBS:-16}"
bash "$c8/cann-build/cann-ops-transformer-qfac8_linux-$(uname -m).run" \
    --quiet --install-path="$c8/install"

(
    cd "$ops_source/torch_extension"
    TORCH_EXTENSION_OPS=quant_flash_attn,quant_flash_attn_metadata TORCH_EXTENSION_VENDOR=qfac8 \
        "$python" setup.py bdist_wheel --bdist-dir "$c8/wheel-build" --dist-dir "$c8/wheels"
)
"$python" -m pip install --upgrade --no-deps --target "$c8/python" \
    "$c8/wheels"/cann_ops_transformer_qfac8-*.whl

(
    cd "$flashinfer_source"
    "$python" -B -m flashinfer.operators generate
    "$python" -B -m flashinfer.aot --freeze --all
    "$python" -B -m flashinfer.aot \
        --kernel-id ascendc/attention/quant_flash_attn/native/Ascend950 \
        --kernel-id ascendc/attention/quant_flash_attn_metadata/native/Ascend950 \
        --cache-dir "$build/fi-cache" --output-dir "$build/fi-packages"
    "$python" -B -m flashinfer.aclnn.build --output-dir "$build/fi-adapter"
)

"$python" - "$build" "$flashinfer_source" "$python" <<'PY'
import json
from pathlib import Path
import shlex
import sys

build = Path(sys.argv[1])
variables = {
    'OPS_TRANSFORMER_C8_RELEASE': build / 'ops-transformer-c8',
    'FLASHINFER_ROOT': sys.argv[2],
    'QFA_PYTHON': sys.argv[3],
    'FLASHINFER_ACLNN_ADAPTER_PATH': build / 'fi-adapter',
}
packages = [(json.loads(path.read_text())['spec']['kernel_id'], path.parent)
            for path in (build / 'fi-packages').glob('*/manifest.json')]
for variable, op in [('FLASHINFER_MAIN_PACKAGE', 'quant_flash_attn'),
                     ('FLASHINFER_METADATA_PACKAGE', 'quant_flash_attn_metadata')]:
    expected = f'ascendc/attention/{op}/native/Ascend950'
    matches = [path for kernel_id, path in packages if kernel_id == expected]
    if len(matches) != 1:
        raise SystemExit(f'Expected one {expected} package in {build / "fi-packages"}: {matches}')
    variables[variable] = matches[0]

env = build / 'packages.env'
env.write_text(''.join(f'export {name}={shlex.quote(str(value))}\n' for name, value in variables.items()))
print(f'Package environment: {env}')
PY
