"""Six paired M1/w/o risk predictor trainings (300 epochs) and six frozen 1500-step tests."""
import argparse
import csv
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import platform
import statistics
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.experiment_scope import ABLATION_PROFILE, validate_protocol
from experiment_plan import build_plan, verify_plan
from run_candidate import run_logged
from run_m1_s0 import write_commands

METRICS = (('aql', 'veh'), ('awt', 's'), ('reference_cr_percent', '%'))


def align_reference_routes(plan, run, reference):
    """Reuse verified route bytes across Python XML attribute/newline conventions.

    Only the newly generated run is written. Require identical XML semantics
    before copying, and verify the reference against its recorded scene IDs.
    """
    from algos.p4_data import sha_file
    reference = Path(reference).resolve(strict=True)
    historical = json.loads((reference / 'plan.json').read_text(encoding='utf-8'))
    if historical['input_sha256'] != plan['input_sha256']:
        raise ValueError('Traffic network, route source or SUMO configuration changed from M1/w/o risk predictor')

    def content(node):
        return (node.tag, sorted(node.attrib.items()), (node.text or '').strip(),
                (node.tail or '').strip(), [content(child) for child in node])

    routes = []
    for split in ('train', 'validation', 'test', 'test-nominal'):
        source = reference / 'scenarios' / split / 'routes.xml'
        destination = run / 'scenarios' / split / 'routes.xml'
        if sha_file(source) != historical['scenarios'][split]['scenario_id']:
            raise ValueError('Historical route file changed: ' + split)
        if content(ET.parse(str(source)).getroot()) != content(ET.parse(str(destination)).getroot()):
            raise ValueError('Generated traffic differs from historical M1/w/o risk predictor: ' + split)
        routes.append((split, source, destination))
    for split, source, destination in routes:
        destination.write_bytes(source.read_bytes())
        plan['scenarios'][split]['scenario_id'] = sha_file(destination)
    manifest_path = run / 'scenarios/scenarios.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    for split in manifest['scenarios']:
        manifest['scenarios'][split] = plan['scenarios'][split]
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding='utf-8')
    plan['scenario_sha256'] = {str(p.resolve()): sha_file(p)
                               for p in (run / 'scenarios').rglob('*') if p.is_file()}


def verify_comparison_reference(plan, reference):
    """Require PPO's common scenario/reward/budget to match the completed M1/w/o risk predictor run."""
    from algos.p4_data import sha_file
    reference = Path(reference).resolve(strict=True)
    historical = json.loads((reference / 'plan.json').read_text(encoding='utf-8'))
    summary = json.loads((reference / 'summary.json').read_text(encoding='utf-8'))
    old, new = historical['protocol'], plan['protocol']
    if old.get('profile') != 'm1-s0-paired-v1' or not summary.get('completed'):
        raise ValueError('Comparison reference must be a completed M1/w/o risk predictor paired run')
    for key in ('training_seeds', 'evaluation', 'metric_schema', 'reward_version', 'storage'):
        if old.get(key) != new.get(key):
            raise ValueError('PPO comparison reference differs in ' + key)
    for key in ('episodes', 'episode_decisions', 'decision_steps'):
        if old['online'].get(key) != new['online'].get(key):
            raise ValueError('PPO comparison reference differs in online.' + key)
    if historical['input_sha256'] != plan['input_sha256']:
        raise ValueError('Traffic network, route source or SUMO configuration changed from M1/w/o risk predictor')
    for split in ('train', 'test-nominal'):
        for key in ('scenario_id', 'route_hashes'):
            if historical['scenarios'][split][key] != plan['scenarios'][split][key]:
                raise ValueError('PPO comparison scenario differs: ' + split + '.' + key)
    evidence = dict(run_dir=str(reference), plan_sha256=sha_file(reference / 'plan.json'),
                    summary_sha256=sha_file(reference / 'summary.json'))
    if plan.get('comparison_reference', evidence) != evidence:
        raise ValueError('Frozen comparison reference changed')
    return evidence


def load_profile(path, profile='m1-s0-paired-v1'):
    protocol = json.loads(Path(path).read_text(encoding='utf-8-sig'))
    if protocol.get('profile') != profile:
        raise ValueError('This entry requires profile ' + profile)
    return validate_protocol(protocol)


def jobs_for(run, protocol, device, tensorboard_root):
    jobs = []
    for variant in protocol['experiments']:
        for seed in protocol['training_seeds']:
            model = run / 'online' / variant / str(seed)
            tested = run / 'closed-loop' / variant / str(seed) / 'nominal' / str(seed)
            base = [sys.executable, '-u', '-B', str(ROOT / 'scripts/p5_worker.py'),
                    '--plan', str(run / 'plan.json'), '--variant', variant,
                    '--seed', str(seed), '--device', device]
            for mode, output, extra in (
                    ('train', model, ['--tensorboard-root', str(tensorboard_root)]),
                    ('evaluate', tested, ['--density', 'nominal', '--model-dir', str(model)])):
                jobs.append(dict(name='{}-{}-{}'.format(mode, variant, seed),
                    mode=mode, variant=variant, seed=seed, model_dir=str(model),
                    output=str(output), argv=base[:4] + [mode] + base[4:]
                    + ['--output', str(output)] + extra))
    return jobs


def audit_training(job, protocol, scene):
    from summarize_experiments import audit_result
    model = Path(job['model_dir'])
    exitcode = model.parents[2] / ('train-{}-{}.exitcode'.format(job['variant'], job['seed']))
    if not exitcode.is_file() or exitcode.read_text().strip() != '0':
        raise ValueError('Paired test requires a successful training exit code')
    result = audit_result(model, job['variant'], 'train', protocol, scene)
    if result.get('seed') != job['seed']:
        raise ValueError('Training seed differs from paired test seed')
    if protocol.get('profile') == ABLATION_PROFILE:
        if (result.get('sac_updates') != 19801 or not result.get('initialized_from_scratch')
                or result.get('online_hyperparameters') != protocol['online']
                or result.get('reward_version') != protocol['reward_version']):
            raise ValueError('Training differs from the completed M1 budget or settings')
        if job['variant'] == 's0':
            if (result['risk_updates'] or result['risk_update_attempts'] or result['risk_sha256']
                    or result['inference']['calls'] or result['rewards']['risk_reward_sum'] != 0):
                raise ValueError('Unexpected risk feedback in w/o risk predictor')
        elif result['risk_update_attempts'] != 19801:
            raise ValueError('Risk update schedule differs from M1')
    expected = protocol['online']['episodes']
    if any(len(list(model.glob(prefix + '-episode-*.json'))) != expected
           for prefix in ('metrics', 'reward')):
        raise ValueError('Expected exactly {} complete training epochs'.format(expected))
    return result


def summarize(run, plan, jobs):
    from summarize_experiments import audit_result
    protocol = plan['protocol']
    scene = plan['scenarios']['test-nominal']['scenario_id']
    per_seed, methods, table = [], {}, []
    for job in jobs:
        if job['mode'] != 'evaluate':
            continue
        trained = audit_training(job, protocol, scene)
        result = audit_result(Path(job['output']), job['variant'], 'evaluate', protocol, scene)
        if (result.get('evaluation_seed') != job['seed'] or
                result['actor_sha256'] != trained['actor_sha256'] or
                result.get('risk_sha256') != trained.get('risk_sha256')):
            raise ValueError('Test used a different seed or checkpoint')
        per_seed.append(dict(method=job['variant'], seed=job['seed'],
            training=job['model_dir'], test=job['output'], **result['metrics']))
    for method in protocol['experiments']:
        rows = [r for r in per_seed if r['method'] == method]
        if sorted(r['seed'] for r in rows) != sorted(protocol['training_seeds']):
            raise ValueError('Incomplete or duplicated paired seed results')
        methods[method] = {}
        for metric, unit in METRICS:
            values = [r[metric] for r in rows]
            # Undefined CR stays missing; do not fabricate zero or omit a seed.
            measured = all(v is not None and math.isfinite(v) for v in values)
            entry = dict(values=values, n=3, unit=unit,
                mean=statistics.mean(values) if measured else None,
                std=statistics.stdev(values) if measured else None,
                definition='one complete 1500-step result per seed; sample SD, ddof=1')
            methods[method][metric] = entry
            table.append(dict(method=method, metric=metric, unit=unit, n=3,
                              mean=entry['mean'], sample_std=entry['std']))
    summary = dict(completed=True, profile=protocol['profile'],
        protocol_sha256=plan['protocol_sha256'], training_seeds=protocol['training_seeds'],
        evaluation_seeds=protocol['evaluation']['seeds'], paired_one_to_one=True,
        methods=methods, per_seed=per_seed,
        interpretation='Three paired RNG seeds, disjoint train/test routes; descriptive mean and sample SD, no automatic significance claim')
    for name, rows in (('test-per-seed.csv', per_seed), ('test-summary.csv', table)):
        fields = list(dict.fromkeys(k for row in rows for k in row))
        with (run / name).open('x', encoding='utf-8', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=fields)
            writer.writeheader()
            writer.writerows(rows)
    from algos.p5_experiment import write_json
    write_json(run / 'summary.json', summary)
    return summary


def execute(run, plan, jobs, phase):
    from summarize_experiments import audit_result
    verify_plan(plan)
    protocol = plan['protocol']
    if protocol.get('profile') == 'ppo-paired-v1':
        verify_comparison_reference(plan, plan['comparison_reference']['run_dir'])
    if len(jobs) != 2 * len(protocol['experiments']) * len(protocol['training_seeds']):
        raise ValueError('Exactly one training and one paired test per method/seed are required')
    train_argv = jobs[0]['argv']
    expected = jobs_for(run, protocol, train_argv[train_argv.index('--device') + 1],
                        Path(train_argv[train_argv.index('--tensorboard-root') + 1]))
    if jobs != expected:
        raise ValueError('Paired job paths, seeds or commands differ from the protocol')
    scene = plan['scenarios']['test-nominal']['scenario_id']
    selected = [job for job in jobs if phase == 'all' or
                job['mode'] == ('train' if phase == 'train' else 'evaluate')]
    if phase == 'test':
        # Audit all six models before the first standalone test starts.
        for job in selected:
            audit_training(job, protocol, scene)
    previous = json.loads((run / 'commands.json').read_text()) if (run / 'commands.json').exists() else []
    commands = {row['name']: row for row in previous}
    for job in selected:
        print('[job] ' + job['name'], flush=True)
        output = Path(job['output'])
        exitcode = run / (job['name'] + '.exitcode')
        trained = audit_training(job, protocol, scene) if job['mode'] == 'evaluate' else None
        reused = (job['mode'] == 'evaluate' and exitcode.is_file()
                  and exitcode.read_text().strip() == '0' and output.is_dir())
        if not reused:
            if output.exists() or exitcode.exists():
                raise ValueError('Refusing to overwrite an existing or incomplete job: ' + job['name'])
            code = run_logged(job['argv'], run / (job['name'] + '.log'))
            exitcode.write_text(str(code) + '\n', encoding='utf-8')
            commands[job['name']] = dict(name=job['name'], argv=job['argv'], exitcode=code)
            write_commands(run / 'commands.json', list(commands.values()))
            if code:
                raise RuntimeError(job['name'] + ' failed; its test and subsequent jobs were not started')
        if job['mode'] == 'train':
            audit_training(job, protocol, scene)
        else:
            result = audit_result(output, job['variant'], 'evaluate', protocol, scene)
            if (result.get('evaluation_seed') != job['seed'] or
                    result['actor_sha256'] != trained['actor_sha256'] or
                    result.get('risk_sha256') != trained.get('risk_sha256')):
                raise ValueError('Paired evaluation checkpoint/seed mismatch')
            if not (output / 'test-curves.csv').exists():
                from export_test_curves import export
                export(output, output / 'test-curves.csv')
    if phase != 'train' and not (run / 'summary.json').exists():
        summarize(run, plan, jobs)


def main(profile='m1-s0-paired-v1', protocol_name='m1_s0_paired.json'):
    description = ('Three PPO trainings (300 x 1000 decisions) and three same-seed frozen '
                   '1500-step tests.' if profile == 'ppo-paired-v1' else __doc__)
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--phase', choices=('all', 'train', 'test'), default='all')
    parser.add_argument('--protocol', type=Path, default=ROOT / 'plan/p5' / protocol_name)
    parser.add_argument('--run-dir', type=Path, help='New exact directory for all/train; existing trained directory for test')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--tensorboard-root', type=Path, default=ROOT / 'tensorboard_logs/p5')
    parser.add_argument('--prepare-only', action='store_true')
    if profile == 'ppo-paired-v1':
        parser.add_argument('--reference-run', type=Path, default=ROOT / 'plan/p5/runs' /
                            'm1-s0-300ep-20261203T090407826661977',
                            help='Completed historical M1/w/o risk predictor run used to audit comparison fairness')
    args = parser.parse_args()
    if args.phase == 'test' and (args.run_dir is None or args.prepare_only):
        parser.error('Standalone test requires --run-dir and cannot use --prepare-only')
    if not args.prepare_only and args.device == 'cuda':
        import torch
        if platform.system() != 'Linux' or not torch.cuda.is_available():
            parser.error('CUDA execution requires Linux and available CUDA')
    if args.phase == 'test':
        run = args.run_dir.resolve(strict=True)
        plan = json.loads((run / 'plan.json').read_text())
        validate_protocol(plan['protocol'])
        if plan['protocol'].get('profile') != profile:
            parser.error('Selected run is not the three-seed paired profile')
        jobs = json.loads((run / 'jobs.json').read_text())
        for job in jobs:
            job['argv'][job['argv'].index('--device') + 1] = args.device
    else:
        protocol = load_profile(args.protocol, profile)
        from algos.p5_experiment import make_directory, write_json
        run = (args.run_dir or ROOT / 'plan/p5/runs' / (
            datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ') + '-' + profile)).resolve()
        make_directory(run, new=True)
        plan = build_plan(run, protocol)
        if profile == 'ppo-paired-v1':
            align_reference_routes(plan, run, args.reference_run)
            plan['comparison_reference'] = verify_comparison_reference(plan, args.reference_run)
        jobs = jobs_for(run, protocol, args.device, args.tensorboard_root.resolve())
        write_json(run / 'plan.json', plan)
        write_json(run / 'jobs.json', jobs)
        write_json(run / 'selection.json', dict(variants=protocol['experiments'], paired_seeds=protocol['training_seeds']))
    print('Run directory: ' + str(run), flush=True)
    count = len(plan['protocol']['experiments']) * len(plan['protocol']['training_seeds'])
    print('{} trainings: 300 x 1000 decisions; {} paired tests: 1500 simulation steps'.format(count, count), flush=True)
    if not args.prepare_only:
        execute(run, plan, jobs, args.phase)
    return 0


if __name__ == '__main__':
    sys.exit(main())
