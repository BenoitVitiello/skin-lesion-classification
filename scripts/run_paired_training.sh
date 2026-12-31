#!/usr/bin/env bash
# From the repository root. Fit both sets of adjustments before opening the test split.
set -euo pipefail

export PYTHONHASHSEED=42
python_bin=${PYTHON_BIN:-python3}
python=("$python_bin")
if [[ ${LOCAL_CPU:-0} == 1 ]]; then
    python+=(-m src.local_runtime)
fi

stamp=${STAMP:-$(date +%Y%m%d_%H%M%S)}
cnn="paired_cnn_$stamp"
eff="paired_effb0_$stamp"
report="results/paired_report_$stamp"
for path in "results/$cnn" "results/$eff" "$report"; do
    if [[ -e "$path" ]]; then
        echo "Already exists: $path" >&2
        exit 1
    fi
done

train=(--seed 42 --split-seed 42 --split-group lesion --image-size 160 --batch-size 64
       --epochs 30 --early-stopping-patience 30 --cache-datasets --top-k-checkpoints 3)
infer=(--ensemble-top-k 3 --tta-scheme dihedral_v2 --tta-rounds 6)

"${python[@]}" -m src.train "${train[@]}" --results-dir results --run-name "$cnn" --model-family custom_cnn
"${python[@]}" -m src.train "${train[@]}" --results-dir results --run-name "$eff" --model-family transfer \
    --backbone efficientnetb0 --split-manifest "results/$cnn/splits.csv"

for run in "$cnn" "$eff"; do
    "$python_bin" scripts/audit_data_integrity.py --results-dir results --run-name "$run" --hash-check
    "${python[@]}" scripts/finalize_run.py --results-dir results --run-name "$run" "${infer[@]}"
done

for run in "$cnn" "$eff"; do
    "${python[@]}" -m src.evaluate --results-dir results --run-name "$run" "${infer[@]}" --cache-dataset
    "$python_bin" -m scripts.audit_prediction_rigor --run-dir "results/$run" \
        --output-dir "results/$run/rigor_audit" --replicates 2000 --seed 20260907
done

"$python_bin" -m reports.paired_20261227.export --cnn-dir "results/$cnn" \
    --efficientnet-dir "results/$eff" --output-dir "$report"
"$python_bin" reports/paired_20261227/render.py --input-dir "$report"
echo "Comparison saved in $report"
