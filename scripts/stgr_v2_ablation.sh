#!/usr/bin/env bash
# V3: share M1, reuse verified S0 and train B0 and A_B.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/stgr_v2_comparison.sh"
run_stgr_group ablation
