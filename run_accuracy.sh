#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo 'Usage: bash run_accuracy.sh RESULTS_DIR [reference|accuracy]' >&2
    exit 2
fi
phase=${2:-all}
case "$phase" in
    all|reference|accuracy) ;;
    *) echo "Unknown accuracy phase: $phase" >&2; exit 2 ;;
esac

suite_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$1"
results=$(cd "$1" && pwd)
cd "$suite_root"

python=${QFA_PYTHON:-python3}
export PYTHONDONTWRITEBYTECODE=1
: "${FLASHINFER_MAIN_PACKAGE:?Set the FlashInfer QFA AOT package directory}"
: "${FLASHINFER_METADATA_PACKAGE:?Set the FlashInfer metadata AOT package directory}"
flashinfer_root=${FLASHINFER_ROOT:-"$(dirname "$suite_root")/flashinfer-ascend"}
fi_vendors="$FLASHINFER_MAIN_PACKAGE/packages/vendors/flashinfer_quant_flash_attn:$FLASHINFER_METADATA_PACKAGE/packages/vendors/flashinfer_quant_flash_attn_metadata"
export FLASHINFER_AOT_PATHS="$FLASHINFER_MAIN_PACKAGE:$FLASHINFER_METADATA_PACKAGE"
export FLASHINFER_ACLNN_ADAPTER_PATH=${FLASHINFER_ACLNN_ADAPTER_PATH:-"$flashinfer_root/build/generated/flashinfer/data/aclnn"}
export FLASHINFER_NPU_JIT_DISABLE=1
export PYTHONPATH="$flashinfer_root:${PYTHONPATH:-}"

export ASCEND_CUSTOM_OPP_PATH="$fi_vendors"
case_sets=(document bench16k qwen3_8b)
layouts=(PA_NZ PA_BNBD PA_BBND)

accuracy_cache() {
    if [[ $1 == qwen3_8b ]]; then
        printf '%s\n' "$results/reference/qwen3_8b-cache"
    else
        printf '%s\n' "$results/reference/cache"
    fi
}

generate_reference() {
    local case_set layout cache stages output
    for case_set in "${case_sets[@]}"; do
        cache=$(accuracy_cache "$case_set")
        for layout in PA_BBND PA_BNBD PA_NZ; do
            # Reuse the BBND input ID and CPU golden for every other layout.
            stages=npu,compare
            if [[ $layout == PA_BBND ]]; then
                stages=gen,cpu,npu,compare
            fi
            output="$results/reference/${case_set}_${layout}"
            mkdir -p "$cache" "$output"
            printf 'Reference %s %s on NPU %s\n' "$case_set" "$layout" "${REFERENCE_DEVICE:-0}"
            "$python" -B -m pytest -q -p no:cacheprovider \
                qfa_mxfp4_test/test_quant_flash_attn_func_rdv.py --scope small \
                --accuracy-case-set "$case_set" --kv-layout "$layout" --quant-schema 2 \
                --device-id "${REFERENCE_DEVICE:-0}" --package flashinfer \
                --reference-threads "${REFERENCE_THREADS:-1}" --golden-mode "$stages" --cache-dir "$cache" \
                --junitxml="$output/junit.xml" 2>&1 | tee "$output/pytest.log"
        done
    done
}

run_accuracy_layout() {
    local layout=$1 device=$2 case_set cache output failed=0
    for case_set in "${case_sets[@]}"; do
        cache=$(accuracy_cache "$case_set")
        output="$results/accuracy/${case_set}_${layout}"
        mkdir -p "$output"
        printf 'Accuracy %s %s on NPU %s\n' "$case_set" "$layout" "$device"
        if ! "$python" -B -m pytest -q -p no:cacheprovider \
            qfa_mxfp4_test/test_quant_flash_attn_func_rdv.py --scope small \
            --accuracy-case-set "$case_set" --kv-layout "$layout" --quant-schema 2 \
            --device-id "$device" --package flashinfer --golden-mode npu,compare --npu-mode "${ACCURACY_MODE:-eager}" \
            --reference-c4-cache-dir "$cache" --cache-dir "$output/records" \
            --junitxml="$output/junit.xml" >"$output/pytest.log" 2>&1; then
            failed=1
        fi
        tail -2 "$output/pytest.log"
    done
    return "$failed"
}

if [[ $phase == reference ]]; then
    generate_reference
    exit 0
fi

read -r -a devices <<< "${ACCURACY_DEVICES:-4 5 6}"
if [[ ${#devices[@]} != 3 ]]; then
    echo 'ACCURACY_DEVICES must contain one device per KV layout' >&2
    exit 2
fi
if [[ $phase == all ]]; then
    generate_reference
fi

jobs=()
for i in "${!layouts[@]}"; do
    run_accuracy_layout "${layouts[$i]}" "${devices[$i]}" &
    jobs+=("$!")
done
failed=0
for job in "${jobs[@]}"; do
    wait "$job" || failed=1
done
exit "$failed"
