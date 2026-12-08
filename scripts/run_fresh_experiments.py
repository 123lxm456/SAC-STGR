"""M1/PPO 200-epoch trainings and M1/FCFS/PPO paired 1000-step frozen tests."""
import argparse
import csv
import json
import math
from pathlib import Path
import statistics
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src/sac_rwb'))
from algos.experiment_scope import validate_protocol
from algos.p5_experiment import make_directory, write_json
from experiment_plan import build_plan, verify_plan
from run_m1_s0_paired import jobs_for as policy_jobs, audit_training
from run_candidate import run_logged
from summarize_experiments import audit_result, METRICS


def jobs_for(run, protocol, device, tensorboard):
    return [j for j in policy_jobs(run, protocol, device, tensorboard)
            if not (j['variant']=='fcfs' and j['mode']=='train')]


def write_test_tensorboard(output, event_dir, result, horizon):
    """Publish complete measured curves atomically, never accept partial logs."""
    from tensorboard_live import ScalarWriter, log_episode
    from algos.journal_io import open_journal
    from algos.p5_metrics import PhysicalMetrics
    signature = dict(physical_sha256=result['physical_sha256'],
                     horizon=horizon, rewards=result['rewards'])
    marker = event_dir/'complete.json'
    if event_dir.exists():
        if not marker.is_file() or json.loads(marker.read_text(encoding='utf-8'))!=signature:
            raise ValueError('Incomplete or different test TensorBoard output: '+str(event_dir))
        return
    make_directory(event_dir.parent)
    # Only a completed directory becomes visible under the final run name.
    # TemporaryDirectory owns and cleans its partial events after an exception.
    with tempfile.TemporaryDirectory(prefix=event_dir.name+'.pending-', dir=str(event_dir.parent)) as name:
        pending = Path(name)
        writer = ScalarWriter(pending)
        metrics = PhysicalMetrics()
        try:
            with open_journal(output/'physical.jsonl',text=True) as stream:
                for line in stream:
                    metrics.add(json.loads(line))
                    log_episode(writer,metrics.summary(),metrics.steps)
            if metrics.steps!=horizon or metrics.summary()!=result['metrics']:
                raise ValueError('TensorBoard trajectory differs from audited test result')
            for key,value in result['rewards'].items():
                if isinstance(value,(int,float)) and math.isfinite(value):
                    writer.add_scalar('evaluation_reward/'+key,value,horizon)
            writer.flush()
        finally:
            writer.close()
        write_json(pending/'complete.json',signature)
        pending.rename(event_dir)


def summarize(run, plan, jobs):
    p = plan['protocol']
    scene = plan['scenarios']['test-nominal']['scenario_id']
    rows = []
    for j in jobs:
        if j['mode'] != 'evaluate':
            continue
        r = audit_result(Path(j['output']), j['variant'], 'evaluate', p, scene)
        if r.get('evaluation_seed') != j['seed']:
            raise ValueError('Test seed differs from paired plan')
        if j['variant'] != 'fcfs':
            trained = audit_training(j, p, scene)
            if any(r.get(k) != trained.get(k) for k in ('actor_sha256','risk_sha256')):
                raise ValueError('Test checkpoint mismatch')
        rows.append(dict(method=j['variant'], seed=j['seed'], **r['metrics'],
                         evaluation_reward_sum=r['rewards']['reward_sum'],
                         evaluation_reward_mean=r['rewards']['reward_mean']))
    summary = {}
    for method in p['experiments']:
        selected = [r for r in rows if r['method']==method]
        if [r['seed'] for r in selected] != p['training_seeds']:
            raise ValueError('Incomplete paired test matrix')
        summary[method] = {}
        for key in (*METRICS, 'collision_pair_events', 'collision_events_per_1000_departed',
                    'evaluation_reward_sum', 'evaluation_reward_mean'):
            values = [r[key] for r in selected]
            finite = all(v is not None and math.isfinite(v) for v in values)
            summary[method][key] = dict(values=values, n=3,
                mean=statistics.mean(values) if finite else None,
                sample_std=statistics.stdev(values) if finite else None)
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with (run/'test-per-seed.csv').open('x', newline='', encoding='utf-8') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    write_json(run/'summary.json', dict(completed=True, methods=summary,
        protocol_sha256=plan['protocol_sha256'], reward_version=p['reward_version'],
        metric_schema=p['metric_schema'], implementation_revision=p['implementation_revision'],
        paired_seeds=p['training_seeds'],
        interpretation='Three seeds; sample SD ddof=1; same physical-progress-v4 evaluation reward with zero learned risk; descriptive, no superiority claim'))


def execute(run, plan, jobs, phase, tensorboard):
    verify_plan(plan)
    p = plan['protocol']
    scene = plan['scenarios']['test-nominal']['scenario_id']
    if phase == 'test':
        for job in jobs:
            if job['mode']=='evaluate' and job['variant']!='fcfs':
                audit_training(job, p, scene)
    for j in jobs:
        if phase!='all' and j['mode']!=('train' if phase=='train' else 'evaluate'):
            continue
        output = Path(j['output'])
        marker = run/(j['name']+'.exitcode')
        trained = audit_training(j,p,scene) if j['mode']=='evaluate' and j['variant']!='fcfs' else None
        if marker.exists() and marker.read_text().strip()=='0':
            result = audit_result(output,j['variant'],j['mode'],p,scene)
        else:
            if output.exists() or marker.exists():
                raise ValueError('Refusing to overwrite incomplete job: '+j['name'])
            print('[job] '+j['name'], flush=True)
            code = run_logged(j['argv'], run/(j['name']+'.log'))
            marker.write_text(str(code)+'\n', encoding='utf-8')
            if code:
                raise RuntimeError(j['name']+' failed; stopping')
            result = audit_result(output,j['variant'],j['mode'],p,scene)
        if j['mode']=='train':
            audit_training(j,p,scene)
        else:
            if result.get('evaluation_seed')!=j['seed']:
                raise ValueError('Wrong test seed')
            if trained and any(result.get(k)!=trained.get(k) for k in ('actor_sha256','risk_sha256')):
                raise ValueError('Frozen test model mismatch')
            event_dir = tensorboard/run.name/('test-'+j['variant']+'-'+str(j['seed']))
            write_test_tensorboard(output,event_dir,result,p['evaluation']['simulation_steps'])
    if phase!='train' and not (run/'summary.json').exists():
        summarize(run,plan,jobs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=('all','train','test'),default='all')
    parser.add_argument('--run-dir',type=Path,required=True)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cuda')
    parser.add_argument('--tensorboard-root',type=Path,default=ROOT/'tensorboard_logs/fresh')
    parser.add_argument('--prepare-only',action='store_true')
    args = parser.parse_args()
    run,tb = args.run_dir.resolve(),args.tensorboard_root.resolve()
    if run.exists():
        plan = json.loads((run/'plan.json').read_text())
        if plan['protocol'].get('profile')!='m1-fcfs-ppo-200-v1':
            raise ValueError('This entry only executes the fresh three-method profile')
        verify_plan(plan)
        jobs = jobs_for(run,plan['protocol'],args.device,tb)
        if json.loads((run/'jobs.json').read_text())!=jobs:
            raise ValueError('Frozen jobs/device/TensorBoard path changed')
    else:
        if args.phase=='test':
            parser.error('Testing requires an existing trained run directory')
        protocol = validate_protocol(json.loads((ROOT/'plan/fresh_experiments.json').read_text()))
        make_directory(run,new=True)
        plan = build_plan(run,protocol)
        jobs = jobs_for(run,protocol,args.device,tb)
        write_json(run/'plan.json',plan)
        write_json(run/'jobs.json',jobs)
    print('Run: '+str(run),flush=True)
    print('6 trainings (200 x 1000 decisions); 9 paired tests (1000 simulation steps); FCFS has no training',flush=True)
    if not args.prepare_only:
        if args.device=='cuda':
            import torch
            if not torch.cuda.is_available():
                parser.error('CUDA is unavailable')
        execute(run,plan,jobs,args.phase,tb)


if __name__=='__main__':
    main()
