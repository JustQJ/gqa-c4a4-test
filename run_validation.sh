#!/usr/bin/env bash
set -euo pipefail

if [[ $# == 2 ]]; then
    here=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
    case "$1" in
        reference|accuracy) exec bash "$here/run_accuracy.sh" "$2" "$1" ;;
        performance) exec bash "$here/run_performance.sh" "$2" ;;
    esac
fi
echo 'Usage: bash run_validation.sh reference|accuracy|performance RESULTS_DIR' >&2
exit 2
