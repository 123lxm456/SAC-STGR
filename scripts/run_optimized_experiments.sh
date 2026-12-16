#!/usr/bin/env bash
# Run only when explicitly invoked on the server; no historical run is resumed.
set -euo pipefail
mode=${1:-single}
case "$mode" in single|four|prepare|verify) ;; *) echo 'Usage: bash scripts/run_optimized_experiments.sh {single|four|prepare|verify}' >&2; exit 2 ;; esac
repo_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$repo_root"
if [[ "$mode" == verify ]]; then
  python -B -m unittest discover -s tests -v
  exit 0
fi
mkdir -p "$repo_root/plan/p5/runs"
batch=$(mktemp -d "$repo_root/plan/p5/runs/optimized-${mode}-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
printf 'New batch: %s\n' "$batch"
if [[ "$mode" == single ]]; then
  python -u -B scripts/run_m1_s0.py --variant both --seed 11 --device cuda \
    --protocol "$repo_root/plan/p5/m1_s0_optimized.json" \
    --output-root "$batch/runs" --tensorboard-root "$batch/tensorboard"
  run=$(python -c 'from pathlib import Path; import sys; plans=list(Path(sys.argv[1]).glob("*/plan.json")); assert len(plans)==1, plans; print(plans[0].parent)' "$batch/runs")
  python -B scripts/plot_run_metrics.py \
    --model-dir "M1=$run/online/m1/11" --model-dir "w/o risk predictor=$run/online/s0/11" \
    --test-dir "M1=$run/closed-loop/m1/11/nominal/11" \
    --test-dir "w/o risk predictor=$run/closed-loop/s0/11/nominal/11" --output "$batch/figures"
else
  extra=()
  if [[ "$mode" == four ]]; then extra=(--execute); fi
  python -u -B scripts/run_experiments.py \
    --protocol "$repo_root/plan/p5/protocol_optimized.json" \
    --variants m1 s0 b0 a_b --output-root "$batch/runs" \
    --tensorboard-root "$batch/tensorboard" "${extra[@]}"
fi
printf 'Artifacts retained: %s\n' "$batch"
printf 'TensorBoard: tensorboard --logdir "%s" --host 127.0.0.1 --port 6006\n' "$batch/tensorboard"
