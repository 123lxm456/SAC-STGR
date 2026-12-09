"""Audit the known FCFS movement fix and retire only old FCFS test attempts.

Run this once before resuming run_fresh_experiments.py --phase all. Never
modifies a model, protocol, traffic input, M1/PPO result, or metric definition.
"""
import argparse
import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from experiment_plan import verify_plan
from run_fresh_experiments import jobs_for

BASELINE = 'src/sac_rwb/algos/system_baselines.py'
RUNNER = 'scripts/run_fresh_experiments.py'
SELF = 'scripts/repair_fcfs_run.py'
OLD_BASELINE = '302e06d4b7c3d1f126318e4c3b860dcca6efb936638c3289e0600a1bf439282e'
V1_BASELINE = 'cd16c6b38f167bf3fbc3ccde670b0a7ab548a0db72a1528f8a1f6429766aef9c'
V1_REPAIR = '126bd95568e6a5a6ae3ab30b5b138f1b4491e61ab4f081da73956b9d7e7efbf1'
FIXED_BASELINE = '2a7fc573e4a93bdca12272431b515d8ab3473336e5aa99026b13552dbe39c4a8'
FIXED_RUNNER = 'bdd28a327e2b3e640f876d755e3d7e75aed19d7bf03e704e55fbe1da1669ce76'
OLD_RUNNER = 'b6185a252b4c1ace3b9ffd78d1cfd5a2240111d14bb2280233f9d5a644aa6b55'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def encoded(value):
    return json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False).encode('utf-8')


def inventory(path):
    paths = sorted(path.rglob('*')) if path.is_dir() else [path]
    result = {}
    for item in paths:
        if item.is_symlink():
            raise ValueError('Repair does not move symlinks: ' + str(item))
        if item.is_file():
            key = item.relative_to(path).as_posix() if path.is_dir() else '.'
            result[key] = digest(item.read_bytes())
    return result


def exact_file(path, data):
    if path.exists():
        if path.read_bytes() != data:
            raise ValueError('Conflicting recovery evidence: ' + str(path))
    else:
        with path.open('xb') as stream:
            stream.write(data)


def repair(run, tensorboard):
    run, tensorboard = Path(run).resolve(), Path(tensorboard).resolve()
    plan_path = run / 'plan.json'
    plan = json.loads(plan_path.read_text(encoding='utf-8'))
    backup = run / 'plan-before-fcfs-movement-v2-fix.json'
    audit = run / 'fcfs-movement-v2-fix.json'
    if plan['protocol'].get('profile') != 'm1-fcfs-ppo-200-v1':
        raise ValueError('FCFS repair requires the frozen fresh profile')
    # Retain an exact original plan, including the previous logging migration.
    original = backup.read_bytes() if backup.exists() else plan_path.read_bytes()
    old = json.loads(original.decode('utf-8'))
    if (old['source_sha256'].get(BASELINE) not in (OLD_BASELINE, V1_BASELINE)
            or (old['source_sha256'].get(BASELINE) == V1_BASELINE
                and old['source_sha256'].get(SELF) != V1_REPAIR)
            or old['source_sha256'].get(RUNNER) not in (OLD_RUNNER, FIXED_RUNNER)
            or digest((ROOT / BASELINE).read_bytes()) != FIXED_BASELINE
            or digest((ROOT / RUNNER).read_bytes()) != FIXED_RUNNER):
        raise ValueError('Repair only accepts the known published FCFS/runner revisions')
    updated = json.loads(json.dumps(old))
    updated['source_sha256'].update({BASELINE: FIXED_BASELINE, RUNNER: FIXED_RUNNER,
                                   SELF: digest(Path(__file__).read_bytes())})
    verify_plan(updated)  # All other source, scenario and input hashes unchanged.
    replacement = encoded(updated)
    if plan_path.read_bytes() not in (original, replacement):
        raise ValueError('Run plan differs from both recorded repair states')
    jobs = json.loads((run / 'jobs.json').read_text(encoding='utf-8'))
    first_args = jobs[0]['argv']
    device = first_args[first_args.index('--device') + 1]
    if jobs != jobs_for(run, old['protocol'], device, tensorboard):
        raise ValueError('Frozen job paths/device/Python/TensorBoard root changed')
    archive = run / 'superseded-attempts/fcfs-movement-v2'
    allowed = []
    for job in jobs:
        if job['variant'] != 'fcfs':
            continue
        name = job['name']
        sources = [(Path(job['output']), archive / name / 'output'),
                   (run / (name + '.exitcode'), archive / name / 'exitcode'),
                   (run / (name + '.log'), archive / name / 'worker.log'),
                   (tensorboard / run.name / ('test-fcfs-' + str(job['seed'])),
                    archive / name / 'tensorboard')]
        allowed.extend(sources)
    allowed.extend((run / name, archive / name)
                   for name in ('summary.json', 'test-per-seed.csv'))
    for source, target in allowed:
        try:
            source.relative_to(tensorboard)
            boundary = tensorboard
        except ValueError:
            boundary = run
        source.resolve().relative_to(boundary)
        target.resolve().relative_to(run)
        if source.is_symlink():
            raise ValueError('Repair does not move symlinks: ' + str(source))
    if audit.exists():
        record = json.loads(audit.read_text(encoding='utf-8'))
        moves = record['moves']
    else:
        moves = [dict(source=str(source), target=str(target), files=inventory(source))
                 for source, target in allowed if source.exists()]
        record = dict(reason='FCFS route/lane mapping and unsupported SUMO 0x33 capability fallback',
                      previous_plan_sha256=digest(original), current_plan_sha256=digest(replacement),
                      protocol_sha256=old['protocol_sha256'],
                      unchanged='M1/PPO code, models and results; protocol, inputs, metrics and rewards',
                      moves=moves)
    if (record['previous_plan_sha256'] != digest(original)
            or record['current_plan_sha256'] != digest(replacement)
            or record['protocol_sha256'] != old['protocol_sha256']):
        raise ValueError('Repair audit does not match the frozen plans')
    pairs = {(str(source), str(target)) for source, target in allowed}
    if plan == updated:
        if not backup.is_file() or not audit.is_file():
            raise ValueError('Completed repair is missing its original audit evidence')
        for move in moves:
            if (move['source'], move['target']) not in pairs:
                raise ValueError('Unexpected path in FCFS repair audit')
            target = Path(move['target'])
            if not target.exists() or inventory(target) != move['files']:
                raise ValueError('Archived FCFS evidence changed: ' + str(target))
        verify_plan(plan)
        print('FCFS repair already completed; no results moved', flush=True)
        return updated
    # Validate every move before making any change; interrupted moves are reusable.
    for move in moves:
        if (move['source'], move['target']) not in pairs:
            raise ValueError('Unexpected path in FCFS repair audit')
        source, target = Path(move['source']), Path(move['target'])
        if source.exists() == target.exists():
            raise ValueError('Repair needs exactly one copy of ' + str(source))
        if inventory(source if source.exists() else target) != move['files']:
            raise ValueError('FCFS attempt evidence changed: ' + str(source))
    exact_file(backup, original)
    exact_file(audit, encoded(record))
    for move in moves:
        source, target = Path(move['source']), Path(move['target'])
        if source.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
    temporary = run / 'plan.fcfs-movement-v2-fix.tmp'
    exact_file(temporary, replacement)
    temporary.replace(plan_path)
    print('FCFS repair complete; old FCFS attempts retained in ' + str(archive), flush=True)
    print('M1/PPO models and results retained; resume the SAME run with --phase all', flush=True)
    return updated


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path, required=True)
    parser.add_argument('--tensorboard-root', type=Path, default=ROOT / 'tensorboard_logs/fresh')
    args = parser.parse_args()
    repair(args.run_dir, args.tensorboard_root)


if __name__ == '__main__':
    main()
