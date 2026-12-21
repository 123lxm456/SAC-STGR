#!/usr/bin/env bash
# Reuse the exact same plan, checkpoints and three M1 test flows.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/stgr_v2_comparison.sh"
run_stgr_group ablation
