#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
run_dir=${1:?supply a fresh output directory}
model_dir=${2:-data/qwen3-8b-nf4}
mkdir "$run_dir"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export HF_HOME="$PWD/data/hf-cache" TRITON_CACHE_DIR="$PWD/data/triton-cache" PYTHONUNBUFFERED=1
py=.venv/bin/python
"$py" -m pytest -q >"$run_dir/tests.log"
"$py" -m cue_agent --verify-repro >"$run_dir/baseline.log"
if [[ ! -e data/gox_earlier_dev.csv ]]; then "$py" -m cue_agent.earlier_gox; fi

for version in original stable; do
  work="$run_dir/$version"
  mkdir "$work"
  "$py" -m cue_agent.investigation_data "$work/corpus" --version "$version" >"$work/corpus.log"
  "$py" -m cue_agent.investigator_sft train --model "$model_dir" --data "$work/corpus" --out "$work/fit" >"$work/train.log" 2>&1
  "$py" -m cue_agent.investigator_sft evaluate --model "$model_dir" --data "$work/corpus" --adapter "$work/fit/adapter" --split validation --out "$work/validation" >"$work/validation.log" 2>&1
  "$py" -m cue_agent.investigation_report "$work/validation" "$work/corpus" "$work/val_report"
done
choice=$("$py" -m cue_agent.investigation_selection "$run_dir/original/val_report" "$run_dir/stable/val_report")
echo "$choice" >"$run_dir/selection.txt"
work="$run_dir/$choice"
"$py" -m cue_agent.investigator_sft evaluate --model "$model_dir" --data "$work/corpus" --adapter "$work/fit/adapter" --split evaluation --out "$run_dir/evaluation" >"$run_dir/evaluation.log" 2>&1
"$py" -m cue_agent.investigation_report "$run_dir/evaluation" "$work/corpus" "$run_dir/report"
"$py" -m cue_agent.investigation_verify "$run_dir/evaluation" "$work/corpus" --model "$model_dir" --version "$choice" >"$run_dir/verify.log"
