"""Run M1/S0: 100 x 1,000 training decisions, then 1,000 frozen test steps.

This single-seed entry is separate from the multi-seed research matrix.
Each successful training job is immediately followed by its own frozen test.
"""
import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import platform
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.experiment_scope import validate_protocol
from experiment_plan import build_plan, verify_plan
from run_candidate import run_logged


def load_profile(path, seed):
    protocol = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if protocol.get('profile') != 'm1-s0-single-v1':
        raise ValueError('Use plan/p5/m1_s0_single.json for this entry')
    protocol['training_seeds'] = [seed]
    protocol['evaluation']['seeds'] = [seed]
    return validate_protocol(protocol)


def jobs_for(run, variants, seed, device, tensorboard_root):
    worker = [sys.executable, '-u', '-B', str(ROOT / 'scripts/p5_worker.py')]
    base = ['--plan', str(run / 'plan.json'), '--seed', str(seed), '--device', device]
    jobs = []
    for variant in variants:
        model = run / 'online' / variant / str(seed)
        test = run / 'closed-loop' / variant / str(seed) / 'nominal' / str(seed)
        for mode, output, extra in (
                ('train', model, ['--tensorboard-root', str(tensorboard_root)]),
                ('evaluate', test, ['--density', 'nominal', '--model-dir', str(model)])):
            jobs.append(dict(name=mode + '-' + variant, variant=variant, mode=mode,
                             output=str(output), argv=worker + [mode] + base
                             + ['--variant', variant, '--output', str(output)] + extra))
    return jobs


def execute(run, plan, jobs):
    from algos.p5_experiment import write_json
    from summarize_experiments import audit_result
    from export_test_curves import export
    verify_plan(plan)
    commands, methods = [], {}
    for job in jobs:
        print('[job] ' + job['name'], flush=True)
        code = run_logged(job['argv'], run / (job['name'] + '.log'))
        (run / (job['name'] + '.exitcode')).write_text(str(code) + '\n', encoding='utf-8')
        commands.append(dict(name=job['name'], argv=job['argv'], exitcode=code))
        write_json(run / 'commands.json', commands)
        if code:
            raise RuntimeError(job['name'] + ' failed; its dependent jobs were not started')
        directory = Path(job['output'])
        result = audit_result(directory, job['variant'], job['mode'], plan['protocol'],
                              plan['scenarios']['test-nominal']['scenario_id'])
        if job['mode'] == 'train':
            if (len(list(directory.glob('metrics-episode-*.json'))) != 100
                    or len(list(directory.glob('reward-episode-*.json'))) != 100):
                raise ValueError('Expected exactly 100 recorded training episodes')
            methods[job['variant']] = dict(training=job['output'],
                                           actor_sha256=result['actor_sha256'])
        else:
            if result['actor_sha256'] != methods[job['variant']]['actor_sha256']:
                raise ValueError('Test did not use its own final trained actor')
            curves = directory / 'test-curves.csv'
            export(directory, curves)
            methods[job['variant']].update(test=job['output'], metrics=result['metrics'],
                                           test_curves=str(curves))
    write_json(run / 'summary.json', dict(
        completed=True, profile='m1-s0-single-v1', complete_matrix=False,
        seed=plan['protocol']['training_seeds'][0], methods=methods,
        interpretation='One common RNG seed and disjoint route splits; descriptive values only, no seed uncertainty'))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('both', 'm1', 's0'), default='both')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--protocol', type=Path, default=ROOT / 'plan/p5/m1_s0_single.json')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'plan/p5/runs')
    parser.add_argument('--tensorboard-root', type=Path, default=ROOT / 'tensorboard_logs/p5')
    parser.add_argument('--prepare-only', action='store_true')
    args = parser.parse_args()
    if args.seed < 0:
        parser.error('--seed must be nonnegative')
    protocol = load_profile(args.protocol, args.seed)
    variants = ('m1', 's0') if args.variant == 'both' else (args.variant,)
    if not args.prepare_only:
        import torch
        if args.device == 'cuda' and (platform.system() != 'Linux' or not torch.cuda.is_available()):
            parser.error('CUDA execution requires Linux and an available CUDA device')
    from algos.p5_experiment import make_directory, write_json
    run = args.output_root.resolve() / (
        datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + args.variant + '-single-' + str(args.seed))
    make_directory(run, new=True)
    plan = build_plan(run, protocol)
    plan.update(selected_variants=list(variants), single_seed_only=True)
    jobs = jobs_for(run, variants, args.seed, args.device, args.tensorboard_root.resolve())
    write_json(run / 'plan.json', plan)
    write_json(run / 'jobs.json', jobs)
    write_json(run / 'selection.json', dict(variants=list(variants), complete_matrix=False))
    write_json(run / 'environment.json', dict(python=sys.version, platform=platform.platform(),
                                             prepare_only=args.prepare_only, device=args.device))
    print('Run directory: ' + str(run), flush=True)
    print('Training: 100 episodes x 1000 decisions = 100000; test: 1000 simulation steps; seed: '
          + str(args.seed), flush=True)
    print('TensorBoard logdir: ' + str(args.tensorboard_root.resolve()), flush=True)
    if not args.prepare_only:
        execute(run, plan, jobs)
        print('Training and frozen tests completed: ' + str(run / 'summary.json'), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
