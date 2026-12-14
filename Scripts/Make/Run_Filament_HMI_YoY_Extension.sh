#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../.."
run=${1:?Supply an output directory}
shift
mkdir -p "$run"
exec 9>"$run/run.lock"
flock -n 9
exec >>"$run/run.log" 2>&1
finish() {
    status=$?
    echo "$status" >"$run/exit-code.txt"
    date -u +%FT%TZ >"$run/finished-utc.txt"
    coverage=$(if [[ -f "$run/tracked/coverage.csv" ]]; then
        awk -F, 'NR>1 {total++; if ($5=="True") passed++} END {printf " Rotations passing coverage: %d/%d.", passed,total}' "$run/tracked/coverage.csv"
    fi)
    curl --fail --silent --show-error --retry 2 --max-time 20 \
        --data-binary "Filament analysis ${run##*/} ended with return code $status.$coverage" https://ntfy.sh/helio-n || :
}
trap finish EXIT
rm -f "$run/exit-code.txt"
date -u +%FT%TZ >"$run/started-utc.txt"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 NUMBA_NUM_THREADS=1 PYTHONUNBUFFERED=1
python=("${CONDA_EXE:-$HOME/miniconda3/bin/conda}" run --no-capture-output -n icme3.12-cuda python)
failure_list="$run/read-failures.json"
if [[ ! -e "$failure_list" ]]; then
    cp Outputs/Filaments/HMI-Whole-Hourly-Full-20261126/read-failures.json "$failure_list"
fi
"${python[@]}" Scripts/Make/Filament_HMI_YoY_Extension.py freeze "$run/frozen" "$@"
paired=("${python[@]}" Scripts/Make/Filament_HMI_Paired.py --output-dir "$run/measurements"
    --previous "$run/frozen" --paths "$run/frozen/paths.parquet" --read-failures "$failure_list"
    --image-workers "${FILAMENT_IMAGE_WORKERS:-32}")
if [[ -f "$run/frozen/hmi-paths.parquet" ]]; then
    paired+=(--hmi-inventory "$run/frozen/hmi-paths.parquet")
fi
"${paired[@]}" --stage select
"${paired[@]}" --stage images
"${python[@]}" Scripts/Make/Filament_HMI_Tracked.py --source "$run/measurements" --output-dir "$run/tracked" \
    --image-workers "${FILAMENT_TRACK_WORKERS:-24}" --propagation-workers "${FILAMENT_TRACK_WORKERS:-24}"
if [[ -n "${FILAMENT_REPORT_YEAR:-}" ]]; then
    "${python[@]}" Scripts/Make/Filament_HMI_YoY_Extension.py summarize "$run/tracked" \
        --months "$FILAMENT_REPORT_YEAR-01" "$FILAMENT_REPORT_YEAR-12"
else
    "${python[@]}" Scripts/Make/Filament_HMI_YoY_Extension.py summarize "$run/tracked"
fi
if [[ -n "${FILAMENT_YOY_RESTORE_FROM:-}" ]]; then
    "${python[@]}" Scripts/Make/Filament_HMI_YoY_Extension.py restore "$run/restored-yoy" \
        --previous "$FILAMENT_YOY_RESTORE_FROM" --rerun "$run/tracked"
fi
touch "$run/COMPLETE"
