"""One fresh SAC ablation paired with the completed M1 run."""
import argparse
import hashlib
from datetime import datetime, timezone
import json
from pathlib import Path
import shutil

from run_fresh_experiments import ROOT, execute, jobs_for, make_directory, write_json
from run_m1_s0_paired import align_reference_routes
from experiment_plan import build_plan, protocol_hash, verify_plan
from algos.experiment_scope import ABLATIONS, ABLATION_NAMES, M1_PROTOCOL_SHA256, ablation_protocol

REFERENCE = ROOT / 'experiments/joint-20261208T141950408833973'
TB = ROOT / 'tensorboard_logs/fresh'


def matches_before_rename(name, expected):
    """Check label-only edits against the original M1 bytes without writing them."""
    source = (ROOT / name).read_bytes()
    for code, label in ABLATION_NAMES.items():
        source = source.replace(label.encode(), code.upper().replace('_', '-').encode())
    return hashlib.sha256(source).hexdigest() == expected


def prepare(variant, run, tb):
    protocol = ablation_protocol(variant)
    reference = json.loads((REFERENCE / 'plan.json').read_text(encoding='utf-8'))
    if protocol_hash(reference['protocol']) != M1_PROTOCOL_SHA256 or reference['protocol_sha256'] != M1_PROTOCOL_SHA256:
        raise ValueError('Wrong M1 reference protocol')
    if (tb / run.name).exists():
        raise FileExistsError(str(tb / run.name))
    make_directory(run, new=True)
    plan = build_plan(run, protocol)
    # These are the entry/validation changes for ablations and the unrelated
    # system baseline adapter. Require identical shared SAC, Env and metrics.
    exceptions = {'scripts/p5_worker.py', 'scripts/run_m1_s0_paired.py', 'scripts/run_fresh_experiments.py',
                  'src/sac_rwb/algos/experiment_scope.py', 'src/sac_rwb/algos/system_baselines.py',
                  'scripts/plot_run_metrics.py'}
    changed = [name for name, digest in reference['source_sha256'].items()
               if name not in exceptions and plan['source_sha256'].get(name) != digest
               and not matches_before_rename(name, digest)]
    if changed:
        raise ValueError('Source differs from M1: ' + ', '.join(changed))
    align_reference_routes(plan, run, REFERENCE)
    plan['paired_reference'] = dict(run=REFERENCE.name, protocol_sha256=M1_PROTOCOL_SHA256)
    verify_plan(plan)
    jobs = jobs_for(run, protocol, 'cuda', tb)
    write_json(run / 'plan.json', plan)
    write_json(run / 'jobs.json', jobs)
    return plan, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    aliases = {label: code for code, label in ABLATION_NAMES.items()}
    parser.add_argument('variant', type=lambda value: aliases.get(value, value),
                        choices=ABLATIONS, help=' | '.join(aliases))
    parser.add_argument('--check-only', action='store_true', help='Prepare in temporary storage without workers')
    args = parser.parse_args()
    if args.check_only:
        from tempfile import TemporaryDirectory
        with TemporaryDirectory() as temp:
            _, jobs = prepare(args.variant, Path(temp) / 'run', Path(temp) / 'tb')
            print([job['name'] for job in jobs])
        return
    import torch
    if not torch.cuda.is_available() or not shutil.which('sumo'):
        parser.error('CUDA and SUMO are required')
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    tag = 'b0-rwb' if args.variant == 'b0' else args.variant
    run = ROOT / 'experiments' / ('ablation-' + tag + '-' + stamp)
    print('Run: {}\nTensorBoard: {}'.format(run, TB / run.name), flush=True)
    plan, jobs = prepare(args.variant, run, TB)
    print(plan['protocol']['experiment_name'], plan['protocol']['predictor_architecture'], flush=True)
    execute(run, plan, jobs, 'all', TB)
    print('Completed: ' + str(run / 'summary.json'), flush=True)


if __name__ == '__main__':
    main()
