#!/usr/bin/env bash
# Both groups share one frozen plan. Only shell files are added so existing
# 804442d8 plans retain their original Python source hashes.
set -euo pipefail

run_stgr_group() (
    cd "$(dirname "${BASH_SOURCE[0]}")/.."
    local group="$1" run="${RUN:-stgr-v2-804442d8}" device="${DEVICE:-cuda}"
    [[ "$run" =~ ^stgr-v2-[a-zA-Z0-9_-]+$ ]] || { echo "Invalid RUN" >&2; exit 2; }
    [[ "$device" == cuda || "$device" == cpu ]] || { echo "Invalid DEVICE" >&2; exit 2; }
    export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
    export PYTHONHASHSEED=0 PYTHONUNBUFFERED=1
    mkdir -p experiments
    exec 9>>"experiments/.$run.lock"
    flock -n 9 || { echo "Another job holds the lock for $run" >&2; exit 1; }
    echo "Group=$group RUN=$run device=$device"
    if [[ "$group" == comparison ]]; then
        python -B scripts/run_mixed_comparison.py preflight --device "$device"
    fi
    if [[ ! -e "experiments/$run" ]]; then
        python -u -B scripts/stgr_v2.py "$run" prepare
    fi
    python -u -B - "$run" "$group" "$device" <<'PY'
from pathlib import Path
import subprocess
import sys
import time

sys.path.insert(0, 'scripts')
from stgr_v2 import check_result, verify
from stgr_v2_batch import destination, matrix

name, group, device = sys.argv[1:]
run = Path('experiments', name).resolve()
groups = dict(comparison=('m1', 'ppo', 'fcfs', 'mixed'),
              ablation=('m1', 's0', 'b0', 'a_b'))
methods = groups[group]
logs = run / 'logs'
plan = verify(run)
logs.mkdir(exist_ok=True)
models = {}


def checked(phase, method, seed, flow, output):
    if not (output / 'result.json').is_file():
        raise RuntimeError('Incomplete job retained for inspection: ' + str(output))
    result = check_result(plan, phase, method, seed, flow, output)
    if phase == 'train':
        models[method, seed] = result
    elif method != 'fcfs':
        trained = models[method, seed]
        if method == 'mixed':
            matches = result['checkpoint_sha256'] == trained['checkpoint_files']['checkpoint.pkl']
        else:
            matches = (result['actor_sha256'] == trained['actor_sha256']
                       and result.get('risk_sha256') == trained.get('risk_sha256'))
        if not matches:
            raise RuntimeError('Evaluation weights differ from training: ' + str(output))


for phase in ('train', 'test'):
    jobs = [j for j in matrix(plan['protocol'], phase) if j[0] in methods]
    skipped = 0
    for index, (method, seed, flow) in enumerate(jobs, 1):
        output = destination(run, phase, method, seed, flow)
        args = [phase, method, str(seed)] + ([flow] if flow else [])
        label = '-'.join(args)
        print('[{}/{}] {}'.format(index, len(jobs), label))
        if output.exists():
            checked(phase, method, seed, flow, output)
            print('SKIP verified', output)
            skipped += 1
            continue
        log = logs / (label + '.log')
        if log.exists():
            log = logs / (label + '-' + str(time.time_ns()) + '.log')
        print('RUN log:', log)
        cmd = [sys.executable, '-u', '-B', 'scripts/stgr_v2.py', name] + args + ['--device', device]
        with log.open('x') as stream:
            subprocess.run(cmd, stdout=stream, stderr=subprocess.STDOUT, check=True)
        checked(phase, method, seed, flow, output)
    verify(run)
    print('{} verified: {} total, {} reused, {} new'.format(
        phase, len(jobs), skipped, len(jobs) - skipped))
PY
)

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
    run_stgr_group comparison
fi
