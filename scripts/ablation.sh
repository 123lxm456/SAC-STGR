#!/usr/bin/env bash
# Run in the sacstgr_train shell, using the same server environment as M1.
set -eo pipefail
cd "$(dirname "$0")/.."
source "$HOME/anaconda3/etc/profile.d/conda.sh"
conda activate SAC_RWB
unset HTTP_PROXY HTTPS_PROXY http_proxy https_proxy ALL_PROXY all_proxy
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONHASHSEED=0
exec python -u -B scripts/run_ablation.py "$@"
