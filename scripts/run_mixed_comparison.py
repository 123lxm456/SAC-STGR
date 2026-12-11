"""Append Wang author-code experiments without changing the completed baseline.

prepare/verify/preflight never start SUMO or training. train/test are explicit.
"""
import argparse
from contextlib import contextmanager
try:
    from importlib import metadata as package_metadata
except ImportError:  # Server Python 3.7.
    import importlib_metadata as package_metadata
import json
from pathlib import Path
import shutil
import statistics
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src/sac_rwb'), str(ROOT / 'scripts')]
from algos.mixed_author.protocol import (BASELINE, SEEDS, atomic_json, canonical_hash,
                                        prepare, read, sha, verify)


@contextmanager
def exclusive_run(run):
    import fcntl
    with (Path(run) / 'execution.lock').open('a') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(stream, fcntl.LOCK_UN)


def preflight(device):
    from algos.mixed_author.learner import effective_config
    import torch
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable')
    config = effective_config(device)
    if shutil.which('sumo') is None:
        raise RuntimeError('SUMO executable is missing from PATH')
    import gym, traci, sumolib
    report = dict(python=sys.version, executable=sys.executable,
                  versions={name: package_metadata.version(name)
                            for name in ('ray', 'torch', 'numpy', 'gym', 'gymnasium', 'traci', 'sumolib', 'tensorboard')},
                  sumo=subprocess.check_output(['sumo', '--version'], universal_newlines=True),
                  cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
                  gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                  device=device, config_summary={key: config[key] for key in
                      ('num_atoms', 'dueling', 'double_q', 'noisy', 'hiddens', 'n_step', 'gamma', 'lr', 'train_batch_size')})
    return report


def adapter_for(plan, device):
    from algos.system_baselines import require_mixed_adapter
    return require_mixed_adapter(plan['protocol']['mixed'], device=device)


def audit_mixed(run, plan, seed, mode):
    from algos.journal_io import journal_digest_size, journal_path
    from algos.p5_metrics import audit_physical
    path = run / 'online/mixed' / str(seed) if mode == 'train' else run / 'closed-loop/mixed' / str(seed) / 'nominal' / str(seed)
    result = read(path / 'result.json')
    if (not result.get('completed') or result.get('variant') != 'mixed'
            or result.get('protocol_sha256') != plan['protocol_sha256']):
        raise ValueError('Incomplete or different mixed result: ' + str(path))
    if mode == 'train':
        if result['seed'] != seed or result['decision_steps'] != 200000 or result['completed_epochs'] != 200 or result['policy_updates'] != 199000:
            raise ValueError('Incorrect author training budget/updates')
        if sha(path / 'checkpoint.pkl') != result['checkpoint_files']['checkpoint.pkl']:
            raise ValueError('Mixed checkpoint changed')
    else:
        if (result['evaluation_seed'] != seed or result['scenario_id'] != plan['scenarios']['test-nominal']['scenario_id']
                or any(result[k] != 0 for k in ('policy_updates', 'sac_updates', 'ppo_updates', 'risk_updates'))):
            raise ValueError('Evaluation seed/scene or frozen-learning contract mismatch')
        if audit_physical(path / 'physical.jsonl') != result['metrics'] or result['metrics']['simulation_steps'] != 1000:
            raise ValueError('Mixed physical audit mismatch')
        if (journal_digest_size(path / 'physical.jsonl')[0] != result['physical_sha256']
                or sha(journal_path(path / 'physical.jsonl')) != result['physical_storage_sha256']):
            raise ValueError('Mixed physical journal digest mismatch')
        trained = read(run / 'online/mixed' / str(seed) / 'result.json')
        if result['checkpoint_sha256'] != trained['checkpoint_files']['checkpoint.pkl']:
            raise ValueError('Test did not use the final checkpoint')
    return result


def summarize(run, plan):
    from algos.p5_metrics import audit_physical
    from algos.journal_io import journal_digest_size, journal_path
    rows = []
    for method in ('m1', 'ppo', 'fcfs', 'mixed'):
        for seed in SEEDS:
            if method == 'mixed':
                audit_mixed(run, plan, seed, 'train')
                result = audit_mixed(run, plan, seed, 'test')
            else:
                directory = Path(plan['baseline']) / 'closed-loop' / method / str(seed) / 'nominal' / str(seed)
                result = read(directory / 'result.json')
                if (audit_physical(directory / 'physical.jsonl') != result['metrics']
                        or journal_digest_size(directory / 'physical.jsonl')[0] != result['physical_sha256']
                        or sha(journal_path(directory / 'physical.jsonl')) != result['physical_storage_sha256']):
                    raise ValueError('Historical physical evidence mismatch')
            rows.append(dict(method=method, seed=seed, protocol_sha256=result['protocol_sha256'], **result['metrics']))
    metrics = ('aql', 'awt', 'reference_cr_percent', 'mean_speed', 'arrived', 'successful_arrivals',
               'collision_pair_events', 'collision_events_per_1000_departed', 'collision_vehicle_fraction',
               'completion_fraction', 'departed', 'unfinished_departed_vehicles')
    aggregate = {}
    for method in ('m1', 'ppo', 'fcfs', 'mixed'):
        aggregate[method] = {}
        for key in metrics:
            values = [row[key] for row in rows if row['method'] == method]
            aggregate[method][key] = dict(mean=statistics.mean(values), std=statistics.stdev(values), n=3)
    target = run / 'comparison'
    target.mkdir(exist_ok=False)
    import csv
    with (target / 'per-seed.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=['method', 'seed', 'protocol_sha256'] + list(rows[0].keys())[3:])
        writer.writeheader()
        writer.writerows(rows)
    atomic_json(target / 'summary.json', dict(aggregate=aggregate, baseline_protocol_sha256=plan['baseline_protocol_sha256'],
                                              mixed_protocol_sha256=plan['protocol_sha256'],
                                              execution=plan['protocol']['mixed']['execution'],
                                              mechanism='flexible', statistics='per seed full horizon; equal weight; sample SD ddof=1'))
    text = ['# Wang author-code comparison', '', 'Execution: {}; mechanism: flexible (on).'.format(plan['protocol']['mixed']['execution']),
            'The author-execution reference is not a common-actuator main comparison.' if plan['protocol']['mixed']['execution'] == 'author' else
            'Common actuator limits: acceleration [-3,3] m/s^2; author 100m observations and reward retained.',
            '', '| Metric | M1 | PPO | FCFS | Wang adapted |', '|---|---|---|---|---|']
    for key in metrics:
        text.append('| ' + key + ' | ' + ' | '.join('{:.6g} ± {:.6g}'.format(aggregate[m][key]['mean'], aggregate[m][key]['std'])
                                                       for m in ('m1', 'ppo', 'fcfs', 'mixed')) + ' |')
    (target / 'results.md').write_text('\n'.join(text) + '\n', encoding='utf-8')
    print(target)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', choices=('prepare', 'verify', 'preflight', 'train', 'test', 'summarize'))
    parser.add_argument('--run', type=Path)
    parser.add_argument('--baseline', type=Path, default=ROOT / 'experiments' / BASELINE)
    parser.add_argument('--execution', choices=('common', 'author'), default='common')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--seed', type=int, choices=SEEDS)
    parser.add_argument('--resume', action='store_true', help='Resume incomplete training at last completed epoch')
    args = parser.parse_args()
    if args.command == 'preflight':
        print(json.dumps(preflight(args.device), indent=2))
        return 0
    if args.run is None:
        parser.error('--run is required')
    run = args.run.resolve()
    if args.command == 'prepare':
        plan = prepare(run, args.baseline, args.execution)
        print('Prepared only; no SUMO/training started: ' + str(run))
        print('protocol_sha256=' + plan['protocol_sha256'])
        return 0
    plan = verify(run)
    if args.command == 'verify':
        print('Frozen protocol, sources, historical result references and scenarios verified')
        return 0
    with exclusive_run(run):
        if args.command == 'summarize':
            summarize(run, plan)
            return 0
        report = preflight(args.device)
        # New evidence only; keep every invocation's runtime evidence.
        runtime_dir = run / 'runtime'
        runtime_dir.mkdir(exist_ok=True)
        import time
        atomic_json(runtime_dir / ('{}-{}.json'.format(args.command, time.time_ns())), report)
        adapter = adapter_for(plan, args.device)
        for seed in ((args.seed,) if args.seed is not None else SEEDS):
            model = run / 'online/mixed' / str(seed)
            if args.command == 'train':
                if (model / 'result.json').exists():
                    audit_mixed(run, plan, seed, 'train')
                    print('Reused audited completed seed {}'.format(seed))
                    continue
                adapter.train(plan['protocol'], plan['scenarios']['train'], seed, model,
                              args.device, resume=args.resume and (model / 'checkpoint.pkl').exists())
                audit_mixed(run, plan, seed, 'train')
            else:
                audit_mixed(run, plan, seed, 'train')
                output = run / 'closed-loop/mixed' / str(seed) / 'nominal' / str(seed)
                if (output / 'result.json').exists():
                    audit_mixed(run, plan, seed, 'test')
                    print('Reused audited frozen test seed {}'.format(seed))
                    continue
                adapter.evaluate(plan['protocol'], plan['scenarios']['test-nominal'], seed, model, output, args.device)
                audit_mixed(run, plan, seed, 'test')
    return 0


if __name__ == '__main__':
    sys.exit(main())
