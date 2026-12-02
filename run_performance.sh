#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 1 ]]; then
    echo 'Usage: bash run_performance.sh RESULTS_DIR' >&2
    exit 2
fi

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

: "${OPS_TRANSFORMER_C8_RELEASE:?Source packages.env for the ops-transformer C8 build}"
c8_vendor="$OPS_TRANSFORMER_C8_RELEASE/install/vendors/qfac8_transformer"
export PYTHONPATH="$OPS_TRANSFORMER_C8_RELEASE/python:$PYTHONPATH"
export ASCEND_CUSTOM_OPP_PATH="$c8_vendor:$fi_vendors"
export LD_LIBRARY_PATH="$c8_vendor/op_api/lib:${LD_LIBRARY_PATH:-}"
device=${PERF_DEVICE:-7}
perf_mode=${PERF_MODE:-eager}
layouts=(PA_NZ PA_BNBD PA_BBND)
test_file=qfa_mxfp4_test/test_quant_flash_attn_perf_rdv.py
# Print the expected cases and whether each still needs a measurement.
list_cases() {
    "$python" -B - "$1" "$2" "$3" "$device" "$perf_mode" <<'PY'
import json
import os
from pathlib import Path
import sys

from qfa_mxfp4_test.quant_flash_attn_paramset_common import LONG_SEQUENCE_SPECS
from qfa_mxfp4_test.quant_flash_attn_paramset_perf_rdv import case_fingerprint, get_cases, with_kv_layout

case_set, layout, directory, device, mode = sys.argv[1:]
records = {}
if os.getenv("RESUME_PERFORMANCE") == "1":
    for path in Path(directory).glob("*.json"):
        record = json.loads(path.read_text())
        records[record["case"]["name"]] = record

long_names = {f"{case_set}_{spec[0]}" for spec in LONG_SEQUENCE_SPECS}
for case in get_cases("small", "all", case_set):
    name = case["name"]
    if os.getenv("PERF_LONG_SEQUENCES_ONLY") == "1" and name not in long_names:
        continue
    expected = with_kv_layout(dict(case, quant_schema=2), layout)
    record = records.get(name, {})
    options = record.get("options", {})
    reusable = (
        record.get("status") == "passed"
        and record.get("case_fingerprint") == case_fingerprint(expected)
        and record.get("metric") == {"eager": "eager_event_us", "graph": "graph_replay_us"}.get(mode)
        and options.get("device_id") == int(device)
        and record.get("environment", {}).get("package") == "cann_ops_transformer_qfac8"
        and options.get("backends") == ["c8", "flashinfer_c4"]
        and tuple(options.get(k) for k in ("warmup", "rounds", "repeats")) == (3, 5, 20)
    )
    print(name, "done" if reusable else "run")
PY
}

failed=0
for case_set in bench16k qwen3_8b; do
    for layout in "${layouts[@]}"; do
        output="$results/performance/${case_set}_${layout}"
        mkdir -p "$output"
        printf 'Performance %s %s on NPU %s\n' "$case_set" "$layout" "$device"
        plan=$(list_cases "$case_set" "$layout" "$output/records")
        targets=()
        report_selection=()
        expected=0
        while read -r name action; do
            report_selection+=(--case-name "$name")
            expected=$((expected + 1))
            if [[ $action == run ]]; then
                targets+=("$test_file::test_quant_flash_attn_performance[$name]")
            fi
        done <<< "$plan"
        if [[ ${#targets[@]} == 0 ]] || "$python" -B -m pytest -q -s -p no:cacheprovider \
            "${targets[@]}" --run-perf \
            --perf-case-set "$case_set" --kv-layout "$layout" --quant-schema 2 \
            --device-id "$device" --package cann_ops_transformer_qfac8 \
            --perf-mode "$perf_mode" --perf-backends c8,flashinfer_c4 \
            --perf-warmup 3 --perf-rounds 5 --perf-repeats 20 \
            --perf-output "$output/records" --junitxml="$output/junit.xml" >>"$output/pytest.log" 2>&1; then
            "$python" -B -m qfa_mxfp4_test.common.perf_report "$output/records" \
                --case-set "$case_set" --kv-layout "$layout" --expected "$expected" \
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
