"""Audit and summarize only the complete original seven-method matrix."""
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.experiment_scope import ALL_VARIANTS, LEARNING_VARIANTS, RISK_VARIANTS
from algos.p4_data import sha_file
from algos.p5_metrics import audit_physical
from algos.journal_io import journal_digest_size, journal_path
from experiment_plan import verify_plan
from run_experiments import jobs_for

METRICS = ('reference_cr_percent', 'aql', 'awt', 'mean_speed', 'arrived')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def describe(values, unit):
    if len(values) < 3 or any(value is None or not math.isfinite(value) for value in values):
        raise ValueError('Three finite independent observations are required')
    return dict(mean=float(np.mean(values)), std=float(np.std(values, ddof=1)),
                values=values, n=len(values), uncertainty_unit=unit)


def audit_result(path, variant, mode, protocol, scene_id):
    result = read(path / 'result.json')
    if not result.get('completed') or result.get('variant') != variant or result.get('protocol_version') != 'original-v1':
        raise ValueError('Missing current completed result: ' + str(path))
    if protocol.get('metric_schema'):
        from experiment_plan import protocol_hash
        if (result.get('protocol_sha256') != protocol_hash(protocol)
                or result.get('metric_schema') != protocol['metric_schema']):
            raise ValueError('Historical metric/reward revision cannot enter the current comparison')
    if mode == 'train':
        if result.get('decision_steps') != protocol['online']['decision_steps']:
            raise ValueError('Incomplete training budget: ' + str(path))
        updates = result.get('ppo_updates') if variant == 'ppo' else result.get('policy_updates') if variant == 'mixed' else result.get('sac_updates')
        if not updates or updates <= 0:
            raise ValueError('No real policy gradient updates: ' + str(path))
        if variant == 'mixed':
            if result.get('algorithm') != 'Rainbow DQN' or not result.get('checkpoint_files'):
                raise ValueError('Missing author Rainbow DQN checkpoint evidence')
            for name, expected in result['checkpoint_files'].items():
                candidate = (path / name).resolve()
                candidate.relative_to(path.resolve())
                if sha_file(candidate) != expected:
                    raise ValueError('Author checkpoint hash mismatch')
        else:
            if sha_file(path / 'actor.pth') != result.get('actor_sha256'):
                raise ValueError('Policy checkpoint hash mismatch')
            if variant in RISK_VARIANTS and sha_file(path / 'risk.pth') != result.get('risk_sha256'):
                raise ValueError('Risk checkpoint hash mismatch')
        return result
    if result.get('scenario_id') != scene_id:
        raise ValueError('Evaluation did not use the common frozen test flow')
    if any(result.get(key, 0) != 0 for key in ('sac_updates', 'ppo_updates', 'risk_updates', 'policy_updates')):
        raise ValueError('Evaluation changed policy/risk weights')
    physical = path / 'physical.jsonl'
    metrics = audit_physical(physical)
    if protocol.get('metric_schema') and 'reference_cr_percent' not in metrics:
        raise ValueError('Current evaluation requires measured reference CR counts')
    if metrics != result.get('metrics') or metrics['simulation_steps'] != protocol['evaluation']['simulation_steps']:
        raise ValueError('Physical metric recomputation or horizon mismatch')
    if journal_digest_size(physical)[0] != result.get('physical_sha256'):
        raise ValueError('Physical trajectory digest mismatch')
    if result.get('physical_storage_sha256') != sha_file(journal_path(physical)):
        raise ValueError('Physical storage digest mismatch')
    return result


def summarize(run, variants=None):
    run = Path(run).resolve()
    plan = read(run / 'plan.json')
    verify_plan(plan)
    protocol = plan['protocol']
    jobs = jobs_for(run, protocol)
    variants = tuple(variants) if variants is not None else ALL_VARIANTS
    if not variants or len(set(variants)) != len(variants) or not set(variants).issubset(ALL_VARIANTS):
        raise ValueError('Unknown or duplicate experiment selection')
    selection = run / 'selection.json'
    if selection.exists() and set(read(selection)['variants']) != set(variants):
        raise ValueError('Summary selection differs from the frozen job selection')
    jobs = [job for job in jobs if job['variant'] in variants]
    saved_jobs = read(run / 'jobs.json')
    if [(j['name'], j['output']) for j in jobs] != [(j['name'], j['output']) for j in saved_jobs]:
        raise ValueError('Frozen job matrix changed or contains additional experiments')
    training, evaluated = {}, {}
    for job in jobs:
        if (run / (job['name'] + '.exitcode')).read_text().strip() != '0':
            raise ValueError('Job did not exit successfully: ' + job['name'])
        result = audit_result(Path(job['output']), job['variant'], job['mode'], protocol,
                              plan['scenarios']['test-nominal']['scenario_id'])
        if job['mode'] == 'train':
            if result.get('seed') != job['seed']:
                raise ValueError('Training seed differs from fixed plan')
            training[(job['variant'], job['seed'])] = result
        else:
            if result.get('evaluation_seed') != job['seed'] or result.get('density') != 'nominal':
                raise ValueError('Evaluation seed or traffic flow differs from fixed plan')
            if job['variant'] != 'fcfs':
                trained = training[(job['variant'], job['training_seed'])]
                for key in ('actor_sha256', 'risk_sha256', 'checkpoint_files'):
                    if trained.get(key) is not None and result.get(key) != trained[key]:
                        raise ValueError('Frozen evaluation used a different model: ' + key)
            evaluated[(job['variant'], job.get('training_seed'), job['seed'])] = result
    methods = {}
    for variant in variants:
        rows = {}
        for metric in METRICS:
            if variant == 'fcfs':
                values = [evaluated[(variant, None, seed)]['metrics'][metric] for seed in protocol['evaluation']['seeds']]
                rows[metric] = describe(values, 'test_scenario_seed; rule has no training seed')
            else:
                values = []
                for training_seed in protocol['training_seeds']:
                    values.append(float(np.mean([evaluated[(variant, training_seed, seed)]['metrics'][metric]
                                                 for seed in protocol['evaluation']['seeds']])))
                rows[metric] = describe(values, 'paired_training_seed; test seeds averaged within each model')
        methods[variant] = rows
    risk_support = [dict(variant=variant, seed=seed, risk_updates=result.get('risk_updates', 0),
                         final_risk_weight=result.get('final_risk_weight'),
                         fully_enabled=result.get('final_risk_weight') == 1.0)
                    for (variant, seed), result in training.items() if variant in RISK_VARIANTS]
    return dict(protocol_version='original-v1', complete_matrix=set(variants) == set(ALL_VARIANTS),
                metric_schema=protocol.get('metric_schema'), reward_version=protocol.get('reward_version'),
                implementation_revision=protocol.get('implementation_revision'), methods=methods,
                risk_branch_support=risk_support,
                training_results=[dict(variant=variant, seed=seed, risk_updates=result.get('risk_updates', 0),
                                       final_risk_weight=result.get('final_risk_weight'),
                                       training_seconds=result.get('training_seconds'),
                                       risk_parameter_count=result.get('risk_parameter_count'))
                                  for (variant, seed), result in training.items()],
                interpretation='Descriptive fixed-metric results; no automatic superiority or significance claim')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--variants', nargs='+', choices=ALL_VARIANTS)
    args = parser.parse_args()
    value = summarize(args.run_dir, variants=args.variants)
    from algos.p5_experiment import write_json
    write_json(args.run_dir / 'summary.json', value)
    print('Selected matrix audited and summarized; complete_matrix={}'.format(value['complete_matrix']))


if __name__ == '__main__':
    main()
