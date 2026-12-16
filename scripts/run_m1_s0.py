"""Run M1/w/o risk predictor: 100 x 1,000 training decisions, then 1,000 frozen test steps.

This single-seed entry is separate from the multi-seed research matrix.
Each successful training job is immediately followed by its own frozen test.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import platform
import sys
import tempfile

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


def write_commands(path, commands):
    """Atomically replace only the mutable command index, not frozen evidence."""
    path = Path(path)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(mode='w', encoding='utf-8', dir=str(path.parent),
                                         prefix='.commands-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            json.dump(commands, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(str(temporary), str(path))
    finally:
        if temporary is not None and temporary.exists():
            temporary.unlink()


def continuation_plan(run, plan):
    """Permit only this orchestration script to differ from the frozen source.

    The original plan is never edited. Every worker, model, reward, metric,
    protocol, input and scenario must still match its frozen hash.
    """
    import copy
    from algos.p4_data import sha_file
    from algos.p5_experiment import write_json
    updated = copy.deepcopy(plan)
    name = 'scripts/run_m1_s0.py'
    if name not in plan.get('source_sha256', {}):
        raise ValueError('Original plan lacks the runner fingerprint')
    updated['source_sha256'][name] = sha_file(ROOT / name)
    updated['continuation'] = dict(original_plan_sha256=sha_file(run / 'plan.json'),
                                  allowed_changed_source=name,
                                  original_runner_sha256=plan['source_sha256'][name],
                                  resumed_runner_sha256=updated['source_sha256'][name])
    verify_plan(updated)
    stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
    if (run / 'commands.json').exists():
        backup = run / ('commands-before-resume-' + stamp + '.json')
        with backup.open('xb') as stream:
            stream.write((run / 'commands.json').read_bytes())
        updated['continuation']['original_commands_sha256'] = sha_file(backup)
        updated['continuation']['original_commands_backup'] = backup.name
    path = run / ('plan-resume-' + stamp + '.json')
    write_json(path, updated)
    return updated, path


def execute(run, plan, jobs, resume=False):
    from algos.p5_experiment import write_json
    from summarize_experiments import audit_result
    from export_test_curves import export
    verify_plan(plan)
    previous_commands = {}
    if resume and (run / 'commands.json').exists():
        previous_commands = {row['name']: row for row in
                             json.loads((run / 'commands.json').read_text(encoding='utf-8'))}
    commands, methods = [], {}
    for job in jobs:
        print('[job] ' + job['name'], flush=True)
        directory = Path(job['output'])
        exitcode = run / (job['name'] + '.exitcode')
        reused = resume and exitcode.is_file() and exitcode.read_text().strip() == '0'
        if reused:
            code = 0
            print('[reuse] Auditing completed ' + job['name'] + '; worker not started', flush=True)
        else:
            if resume and (directory.exists() or exitcode.exists()
                           or (run / (job['name'] + '.log')).exists()):
                raise ValueError('Incomplete existing job requires inspection; refusing to overwrite: ' + job['name'])
            code = run_logged(job['argv'], run / (job['name'] + '.log'))
            exitcode.write_text(str(code) + '\n', encoding='utf-8')
        executed_argv = (previous_commands.get(job['name'], {}).get(
            'argv', job.get('original_argv', job['argv'])) if reused else job['argv'])
        commands.append(dict(name=job['name'], argv=executed_argv,
                             exitcode=code, reused=reused))
        write_commands(run / 'commands.json', commands)
        if code:
            raise RuntimeError(job['name'] + ' failed; its dependent jobs were not started')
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
            if not curves.exists():
                export(directory, curves)
            methods[job['variant']].update(test=job['output'], metrics=result['metrics'],
                                           test_curves=str(curves))
    summary = dict(
        completed=True, profile='m1-s0-single-v1', complete_matrix=False,
        seed=plan['protocol']['training_seeds'][0], methods=methods,
        interpretation='One common RNG seed and disjoint route splits; descriptive values only, no seed uncertainty')
    if (run / 'summary.json').exists():
        if json.loads((run / 'summary.json').read_text(encoding='utf-8')) != summary:
            raise ValueError('Existing final summary differs; refusing to overwrite')
    else:
        write_json(run / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--variant', choices=('both', 'm1', 's0'), default='both')
    parser.add_argument('--seed', type=int, default=11)
    parser.add_argument('--device', default='cuda', choices=('cuda', 'cpu'))
    parser.add_argument('--protocol', type=Path, default=ROOT / 'plan/p5/m1_s0_optimized.json',
                        help='Versioned optimized profile; pass m1_s0_single.json for historical behavior')
    parser.add_argument('--output-root', type=Path, default=ROOT / 'plan/p5/runs')
    parser.add_argument('--tensorboard-root', type=Path, default=ROOT / 'tensorboard_logs/p5')
    parser.add_argument('--prepare-only', action='store_true')
    parser.add_argument('--resume', type=Path, help='Audit completed jobs in this run and execute only missing jobs')
    args = parser.parse_args()
    if args.resume is not None:
        if args.prepare_only:
            parser.error('--resume and --prepare-only cannot be combined')
        run = args.resume.resolve(strict=True)
        plan = json.loads((run / 'plan.json').read_text(encoding='utf-8'))
        if plan.get('protocol', {}).get('profile') != 'm1-s0-single-v1':
            parser.error('Only an existing M1/w/o risk predictor single-seed run can be resumed')
        plan, path = continuation_plan(run, plan)
        jobs = json.loads((run / 'jobs.json').read_text(encoding='utf-8'))
        for job in jobs:
            job['original_argv'] = list(job['argv'])
            index = job['argv'].index('--plan') + 1
            job['argv'][index] = str(path)
        print('Resuming existing run: ' + str(run), flush=True)
        execute(run, plan, jobs, resume=True)
        print('Training and frozen tests completed: ' + str(run / 'summary.json'), flush=True)
        return 0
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
