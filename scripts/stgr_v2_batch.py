"""Enumerate or execute a complete frozen v2 phase, one isolated worker at a time."""
import argparse
import re
import subprocess
import sys

from stgr_v2 import ROOT, check_result, protocol, verify
from algos.mixed_author.protocol import read


def matrix(p, mode):
    if mode not in ('train', 'validation', 'test'):
        raise ValueError(mode)
    training = mode == 'train'
    methods = p['policy_variants'] if training else p['experiments']
    flows = [None] if training else p['evaluation']['densities']
    for method in methods:
        for seed in p['training_seeds']:
            for flow in flows:
                yield method, seed, flow


def destination(run, mode, method, seed, flow):
    if mode == 'train':
        return run / 'online' / method / str(seed)
    return run / mode / method / flow / str(seed)


def audit_phase(run, plan, mode):
    for method, seed, flow in matrix(plan['protocol'], mode):
        output = destination(run, mode, method, seed, flow)
        result = check_result(plan, mode, method, seed, flow, output)
        if mode != 'train' and method != 'fcfs':
            model = run / 'online' / method / str(seed)
            trained = read(model / 'result.json')
            if method == 'mixed':
                matches = result['checkpoint_sha256'] == trained['checkpoint_files']['checkpoint.pkl']
            else:
                matches = (result['actor_sha256'] == trained['actor_sha256']
                           and result.get('risk_sha256') == trained.get('risk_sha256'))
            if not matches:
                raise ValueError('Different evaluation weights: ' + str(output))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('phase', choices=('train', 'validation', 'test'))
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    parser.add_argument('--list-only', action='store_true', help='Print commands without reading or creating a run')
    args = parser.parse_args()
    run = ROOT / 'experiments' / args.run
    if (not re.fullmatch('stgr-v2-[a-zA-Z0-9_-]+', args.run)
            or run.resolve().parent != ROOT / 'experiments'):
        parser.error('Invalid v2 run name')
    if not args.list_only:
        plan = verify(run)
        if args.phase != 'train':
            audit_phase(run, plan, 'train')
    p = protocol() if args.list_only else plan['protocol']
    jobs = list(matrix(p, args.phase))
    for index, (method, seed, flow) in enumerate(jobs, 1):
        cmd = [sys.executable, '-u', '-B', 'scripts/stgr_v2.py', args.run, args.phase,
               method, str(seed)]
        if flow:
            cmd.append(flow)
        cmd.extend(['--device', args.device])
        print('[{}/{}] {}'.format(index, len(jobs), ' '.join(cmd)), flush=True)
        if args.list_only:
            continue
        output = destination(run, args.phase, method, seed, flow)
        if output.exists():
            check_result(plan, args.phase, method, seed, flow, output)
            print('Verified existing job:', output, flush=True)
            continue
        logs = run / 'logs'
        logs.mkdir(exist_ok=True)
        name = '-'.join([args.phase, method, str(seed)] + ([flow] if flow else []))
        with (logs / (name + '.log')).open('x') as log:
            subprocess.run(cmd, cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, check=True)
    if not args.list_only:
        audit_phase(run, verify(run), args.phase)
        print('Verified {} jobs in {}'.format(len(jobs), args.phase), flush=True)


if __name__ == '__main__':
    main()
