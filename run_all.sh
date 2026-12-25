#!/usr/bin/env bash
# Run the pipeline. Stops at the first failure.
#   bash run_all.sh [--force]              steps 2 to 7, from the inputs in data/
#   bash run_all.sh --from-raw [--force]   steps 1 to 7, from rasters in source/
set -euo pipefail
cd "$(dirname "$0")"
PYTHON="${PYTHON:-python}"
raw=0; args=()
for a in "$@"; do
    if [ "$a" = "--from-raw" ]; then raw=1; else args+=("$a"); fi
done
if [ "$raw" = 1 ]; then
    shopt -s nullglob
    "$PYTHON" code/step1_pop_to_grid.py ${args[@]+"${args[@]}"} \
        source/population_worldpop/2015_2023_study_window/*.tif
    "$PYTHON" code/step1b_viirs_to_grid.py ${args[@]+"${args[@]}"} \
        source/nightlights_viirs/*/*.tif source/nightlights_viirs/*/*.tif.gz
fi
for s in step2_gap_score step4_5_sites step6_sensitivity step7_expert_parameters; do
    echo "== $s"
    "$PYTHON" "code/$s.py" ${args[@]+"${args[@]}"}
done
echo "done. outputs in generated/features/"
