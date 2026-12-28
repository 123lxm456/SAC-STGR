#!/usr/bin/env bash
# V3 shares M1 and verifies the frozen V2 baselines before launching jobs.
set -euo pipefail

run_stgr_group() (
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    local group="$1" run="${RUN:-stgr-v3-risk01}" device="${DEVICE:-cuda}"
    [[ "$run" =~ ^stgr-v3-[a-zA-Z0-9_-]+$ ]] || { echo "Invalid RUN" >&2; exit 2; }
    [[ "$device" == cuda || "$device" == cpu ]] || { echo "Invalid DEVICE" >&2; exit 2; }
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
    mkdir -p experiments
    exec 9>>"experiments/.$run.lock"
    flock 9 || { echo "Another job holds the lock for $run" >&2; exit 1; }
    echo "Group=$group RUN=$run device=$device"
    python -u -B scripts/stgr_v3.py "$run" "$group" --device "$device"
)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    run_stgr_group comparison
fi
