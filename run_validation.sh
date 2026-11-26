#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || ( $1 != reference && $1 != accuracy && $1 != performance ) ]]; then
    echo 'Usage: bash run_validation.sh reference|accuracy|performance RESULTS_DIR' >&2
    exit 2
fi
phase=$1
suite_root=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
mkdir -p "$2"
results=$(cd "$2" && pwd)
cd "$suite_root"

: "${ORIGINAL_QFA_RELEASE:?Set the original C4/C8 release directory}"
python=${QFA_PYTHON:-python3}
original_vendor="$ORIGINAL_QFA_RELEASE/install_qfaaivpack/vendors/qfaaivpack_transformer"
original_python="$ORIGINAL_QFA_RELEASE/python_qfaaivpack"
export PYTHONDONTWRITEBYTECODE=1
layouts=(PA_NZ PA_BNBD PA_BBND)
schema=2
case_sets=(document bench16k qwen3_8b)

accuracy_cache() {
    if [[ $1 == qwen3_8b ]]; then
        printf '%s\n' "$ORIGINAL_QFA_RELEASE/qacc/cache_reuse"
    else
        printf '%s\n' "$ORIGINAL_QFA_RELEASE/cache_reuse"
    fi
}

if [[ $phase == reference ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$original_vendor"
    export LD_LIBRARY_PATH="$original_vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
    export PYTHONPATH="$original_python:${PYTHONPATH:-}"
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
                --accuracy-case-set "$case_set" --kv-layout "$layout" --quant-schema "$schema" \
                --device-id "${REFERENCE_DEVICE:-0}" --package cann_ops_transformer_qfaaivpack \
                --reference-threads "${REFERENCE_THREADS:-1}" --golden-mode "$stages" --cache-dir "$cache" \
                --junitxml="$output/junit.xml" 2>&1 | tee "$output/pytest.log"
        done
    done
    exit 0
fi

: "${FLASHINFER_MAIN_PACKAGE:?Set the FlashInfer QFA AOT package directory}"
: "${FLASHINFER_METADATA_PACKAGE:?Set the FlashInfer metadata AOT package directory}"
flashinfer_root=${FLASHINFER_ROOT:-"$(dirname "$suite_root")/flashinfer-ascend"}
fi_vendors="$FLASHINFER_MAIN_PACKAGE/packages/vendors/flashinfer_quant_flash_attn:$FLASHINFER_METADATA_PACKAGE/packages/vendors/flashinfer_quant_flash_attn_metadata"
export FLASHINFER_AOT_PATHS="$FLASHINFER_MAIN_PACKAGE:$FLASHINFER_METADATA_PACKAGE"
export FLASHINFER_ACLNN_ADAPTER_PATH=${FLASHINFER_ACLNN_ADAPTER_PATH:-"$flashinfer_root/build/generated/flashinfer/data/aclnn"}
export FLASHINFER_NPU_JIT_DISABLE=1
export PYTHONPATH="$flashinfer_root:$original_python:${PYTHONPATH:-}"

run_accuracy_layout() {
    local layout=$1 device=$2 case_set cache output failed=0
    for case_set in "${case_sets[@]}"; do
        cache=$(accuracy_cache "$case_set")
        output="$results/accuracy/${case_set}_${layout}"
        mkdir -p "$output"
        printf 'Accuracy %s %s on NPU %s\n' "$case_set" "$layout" "$device"
        if ! "$python" -B -m pytest -q -p no:cacheprovider \
            qfa_mxfp4_test/test_quant_flash_attn_func_rdv.py --scope small \
            --accuracy-case-set "$case_set" --kv-layout "$layout" --quant-schema "$schema" \
            --device-id "$device" --package flashinfer --golden-mode npu,compare --npu-mode "${ACCURACY_MODE:-eager}" \
            --original-c4-cache-dir "$cache" --cache-dir "$output/records" \
            --junitxml="$output/junit.xml" >"$output/pytest.log" 2>&1; then
            failed=1
        fi
        tail -2 "$output/pytest.log"
    done
    return "$failed"
}

if [[ $phase == accuracy ]]; then
    export ASCEND_CUSTOM_OPP_PATH="$fi_vendors"
    read -r -a devices <<< "${ACCURACY_DEVICES:-4 5 6}"
    if [[ ${#devices[@]} != 3 ]]; then
        echo 'ACCURACY_DEVICES must contain one device per KV layout' >&2
        exit 2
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
fi

export ASCEND_CUSTOM_OPP_PATH="$fi_vendors:$original_vendor"
export LD_LIBRARY_PATH="$original_vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
device=${PERF_DEVICE:-7}
perf_mode=${PERF_MODE:-eager}
test_file=qfa_mxfp4_test/test_quant_flash_attn_perf_rdv.py
failed=0
for case_set in bench16k qwen3_8b; do
    selection=$("$python" -B - "$case_set" "${PERF_LONG_SEQUENCES_ONLY:-0}" <<'PY'
import sys
from qfa_mxfp4_test.quant_flash_attn_paramset_common import LONG_SEQUENCE_SPECS
from qfa_mxfp4_test.quant_flash_attn_paramset_perf_rdv import get_cases

case_set, long_only = sys.argv[1:]
long_names = {f'{case_set}_{spec[0]}' for spec in LONG_SEQUENCE_SPECS}
for case in get_cases('small', 'all', case_set):
    if long_only != '1' or case['name'] in long_names:
        print(case['name'])
PY
)
    case_names=()
    report_selection=()
    while IFS= read -r name; do
        case_names+=("$name")
        report_selection+=(--case-name "$name")
    done <<< "$selection"
    for layout in "${layouts[@]}"; do
        output="$results/performance/${case_set}_${layout}"
        mkdir -p "$output"
        printf 'Performance %s %s on NPU %s\n' "$case_set" "$layout" "$device"
        pending=$selection
        if [[ ${RESUME_PERFORMANCE:-0} == 1 ]]; then
            pending=$("$python" -B - "$case_set" "$layout" "$device" "$perf_mode" "$output/records" "${case_names[@]}" <<'PY'
import json
from pathlib import Path
import sys
from qfa_mxfp4_test.quant_flash_attn_paramset_perf_rdv import case_fingerprint, get_cases, with_kv_layout

case_set, layout, device, mode, directory, *case_names = sys.argv[1:]
metric = {'eager': 'eager_event_us', 'graph': 'graph_replay_us'}[mode]
records = {record['case']['name']: record for path in Path(directory).glob('*.json')
           for record in [json.loads(path.read_text())]}
for case in get_cases('small', 'all', case_set):
    if case['name'] not in case_names:
        continue
    record = records.get(case['name'], {})
    options = record.get('options', {})
    expected = with_kv_layout(dict(case, quant_schema=2), layout)
    if (record.get('status') == 'passed' and record.get('case_fingerprint') == case_fingerprint(expected)
            and record.get('metric') == metric and options.get('device_id') == int(device)
            and options.get('backends') == ['c4', 'c8', 'flashinfer_c4']
            and tuple(options.get(k) for k in ('warmup', 'rounds', 'repeats')) == (3, 5, 20)):
        continue
    print(case['name'])
PY
)
        fi
        targets=()
        while IFS= read -r name; do
            if [[ -n $name ]]; then
                targets+=("$test_file::test_quant_flash_attn_performance[$name]")
            fi
        done <<< "$pending"
        if [[ ${#targets[@]} == 0 ]] || "$python" -B -m pytest -q -s -p no:cacheprovider \
            "${targets[@]}" --run-perf \
            --perf-case-set "$case_set" --kv-layout "$layout" --quant-schema "$schema" \
            --device-id "$device" --package cann_ops_transformer_qfaaivpack \
            --perf-mode "$perf_mode" --perf-backends c4,c8,flashinfer_c4 \
            --perf-warmup 3 --perf-rounds 5 --perf-repeats 20 \
            --perf-output "$output/records" --junitxml="$output/junit.xml" >>"$output/pytest.log" 2>&1; then
            "$python" -B -m qfa_mxfp4_test.common.perf_report "$output/records" \
                --case-set "$case_set" --kv-layout "$layout" --expected "${#case_names[@]}" \
                "${report_selection[@]}" --output "$output" || failed=1
        else
            failed=1
        fi
        if [[ -f $output/pytest.log ]]; then
            tail -2 "$output/pytest.log"
        fi
    done
done
if [[ $failed == 0 ]]; then
    "$python" -B - "$results" "${layouts[@]}" <<'PY'
import csv
from pathlib import Path
import sys

results = Path(sys.argv[1])
with (results / 'performance_comparison.csv').open('w', newline='') as combined:
    writer = None
    for layout in sys.argv[2:]:
        for case_set in ('bench16k', 'qwen3_8b'):
            group = results / 'performance' / f'{case_set}_{layout}' / 'comparison.csv'
            with group.open(newline='') as stream:
                reader = csv.DictReader(stream)
                if writer is None:
                    writer = csv.DictWriter(combined, fieldnames=reader.fieldnames)
                    writer.writeheader()
                writer.writerows(reader)
PY
fi
exit "$failed"
