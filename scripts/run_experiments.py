"""Prepare exactly the original seven experiments; --execute runs the complete matrix."""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.experiment_scope import LEARNING_VARIANTS, ALL_VARIANTS
from experiment_plan import build_plan, mixed_readiness, verify_plan
from run_candidate import load_protocol, run_logged


def jobs_for(run, protocol, executable=None):
    if protocol.get('profile') in ('m1-s0-paired-v1', 'ppo-paired-v1'):
        raise ValueError('Use the dedicated paired entry for one-to-one tests, not a cross-product matrix')
    jobs = []
    worker = [executable or sys.executable, '-u', '-B', str(ROOT / 'scripts/p5_worker.py')]
    base = ['--plan', str(run / 'plan.json'), '--device', 'cuda']
    for variant in LEARNING_VARIANTS:
        for seed in protocol['training_seeds']:
            model = run / 'online' / variant / str(seed)
            jobs.append(dict(name='train-{}-{}'.format(variant, seed), mode='train', variant=variant,
                             seed=seed, output=str(model),
                             argv=worker + ['train'] + base + ['--variant', variant, '--seed', str(seed), '--output', str(model)]))
            for test_seed in protocol['evaluation']['seeds']:
                output = run / 'closed-loop' / variant / str(seed) / 'nominal' / str(test_seed)
                jobs.append(dict(name='eval-{}-{}-{}'.format(variant, seed, test_seed), mode='evaluate',
                                 variant=variant, seed=test_seed, training_seed=seed, output=str(output),
                                 argv=worker + ['evaluate'] + base + ['--variant', variant, '--seed', str(test_seed),
                                  '--density', 'nominal', '--model-dir', str(model), '--output', str(output)]))
    for seed in protocol['evaluation']['seeds']:
        output = run / 'closed-loop/fcfs/nominal' / str(seed)
        jobs.append(dict(name='eval-fcfs-' + str(seed), mode='evaluate', variant='fcfs', seed=seed,
                         output=str(output), argv=worker + ['evaluate', '--plan', str(run / 'plan.json'),
                         '--device', 'cpu', '--variant', 'fcfs', '--seed', str(seed), '--output', str(output)]))
    return jobs


def execute_jobs(run, plan, jobs, variants=None):
    verify_plan(plan)
    ready = mixed_readiness(plan['protocol'], device='cuda')
    if any(job['variant'] == 'mixed' for job in jobs) and not ready['ready']:
        raise RuntimeError('Full seven-method suite cannot start: ' + ready['reason'])
    commands = []
    for job in jobs:
        print('[job] ' + job['name'], flush=True)
        code = run_logged(job['argv'], run / (job['name'] + '.log'))
        (run / (job['name'] + '.exitcode')).write_text(str(code) + '\n', encoding='utf-8')
        commands.append(dict(name=job['name'], argv=job['argv'], exitcode=code))
        (run / 'commands.json').write_text(json.dumps(commands, indent=2), encoding='utf-8')
        if code:
            raise RuntimeError('Experiment failed: ' + job['name'])
    from summarize_experiments import summarize
    summary = summarize(run, variants=variants)
    from algos.p5_experiment import write_json
    write_json(run / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-root', type=Path, default=ROOT / 'plan/p5/runs')
    parser.add_argument('--execute', action='store_true')
    parser.add_argument('--protocol', type=Path, default=ROOT / 'plan/p5/protocol_optimized.json',
                        help='Explicit versioned protocol; historical defaults remain available')
    parser.add_argument('--tensorboard-root', type=Path,
                        help='Shared external TensorBoard root for training jobs')
    parser.add_argument('--variants', nargs='+', choices=ALL_VARIANTS,
                        help='Explicit subset; its report is never marked as a complete seven-method matrix')
    args = parser.parse_args()
    if args.variants and len(set(args.variants)) != len(args.variants):
        parser.error('Duplicate experiment names')
    protocol = load_protocol(args.protocol, 'm1')
    if protocol.get('profile') in ('m1-s0-paired-v1', 'ppo-paired-v1'):
        parser.error('Use scripts/run_m1_s0_paired.py or scripts/run_ppo_paired.py for paired tasks')
    readiness = dict(experiments=list(ALL_VARIANTS), mixed=mixed_readiness(protocol),
                     target_execution_completed=False)
    readiness['all_methods_ready'] = readiness['mixed']['ready']
    if args.execute:
        if (args.variants is None or 'mixed' in args.variants) and not readiness['all_methods_ready']:
            parser.error('Full suite blocked before training: ' + readiness['mixed']['reason'])
        import torch
        if platform.system() != 'Linux' or not torch.cuda.is_available() or '4090' not in torch.cuda.get_device_name(0):
            parser.error('Execution requires the target Linux/CUDA/RTX4090 environment')
    from algos.p5_experiment import make_directory, write_json
    run = args.output_root.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
                                      + '-' + protocol.get('implementation_revision', protocol['version']))
    make_directory(run, new=True)
    plan = build_plan(run, protocol)
    jobs = jobs_for(run, protocol)
    if args.variants is not None:
        jobs = [job for job in jobs if job['variant'] in args.variants]
    if args.tensorboard_root is not None:
        for job in jobs:
            if job['mode'] == 'train':
                job['argv'] += ['--tensorboard-root', str(args.tensorboard_root.resolve())]
    write_json(run / 'selection.json', dict(variants=args.variants or list(ALL_VARIANTS),
                                           complete_matrix=set(args.variants or ALL_VARIANTS) == set(ALL_VARIANTS)))
    write_json(run / 'plan.json', plan)
    write_json(run / 'jobs.json', jobs)
    write_json(run / 'readiness.json', readiness)
    write_json(run / 'environment.json', dict(python=sys.version, platform=platform.platform(), prepare_only=not args.execute))
    print('Prepared selected methods, {} training jobs and {} frozen evaluations: {}'.format(
        sum(j['mode'] == 'train' for j in jobs), sum(j['mode'] == 'evaluate' for j in jobs), run), flush=True)
    if not readiness['all_methods_ready']:
        print('Full seven-method execution remains blocked; an explicit ready subset can run: '
              + readiness['mixed']['reason'], flush=True)
    if args.execute:
        execute_jobs(run, plan, jobs, variants=args.variants)
    return 0


if __name__ == '__main__':
    sys.exit(main())
