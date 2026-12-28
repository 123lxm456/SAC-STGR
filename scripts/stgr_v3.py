"""Frozen V3 runs. V2 tasks are read through their own signed-off inventory."""
import argparse
import csv
from copy import deepcopy
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET

from stgr_v2 import ROOT, binding, check_result, protocol
from stgr_v2_batch import destination, matrix
from algos.mixed_author.protocol import atomic_json, canonical_hash, read, sha, sources

BASE = ROOT / 'experiments/stgr-v2-804442d8'

BASE_DIGEST = '04df2975f455cfe8bf1d3eb963bd090d0fcf53f003dead224cf57decfa9f20aa'
INDEX_DIGEST = 'cf7ce92f729565edde6ebaf2e9620d7e5b768a563f40ec520bbdea7ec6213c9e'
# Only the reviewed, opt-in V3 branches can differ in the shared worker.
WORKER = 'f61a0bb812febbbb04b6ed21aee449c3a34d87e4aac0f175c17489daf792ba8d'
NEW = ('m1', 'b0', 'a_b')
REUSE = ('s0', 'ppo', 'fcfs', 'mixed')
GROUPS = dict(comparison=('m1', 'ppo', 'fcfs', 'mixed'), ablation=('m1', 's0', 'b0', 'a_b'))


def require(ok, message):
    if not ok:
        raise ValueError(str(message))


def lf(path):
    return path.read_bytes().replace(b'\r\n', b'\n')


def digest(data):
    return hashlib.sha256(data).hexdigest()


def baseline():
    old = read(BASE / 'plan.json')
    require(old.pop('digest') == canonical_hash(old) == BASE_DIGEST, 'Unknown V2 plan')
    common = protocol()
    manifest = ROOT / 'src/sac_rwb/algos/mixed_author/source_manifest.json'
    common['mixed']['source_manifest_sha256'] = digest(lf(manifest))
    require(dict(common, run_binding=old['protocol']['run_binding']) == old['protocol'],
            'Shared training or evaluation protocol changed')
    expected = dict(old['source_sha256'])
    expected['scripts/p5_worker.py'] = WORKER
    for name, checksum in expected.items():
        raw = (ROOT / name).read_bytes()
        normalized = raw.replace(b'\r\n', b'\n')
        require(checksum in (digest(raw), digest(normalized), digest(normalized.replace(b'\n', b'\r\n'))), 'Unreviewed source change: ' + name)
    require(set(sources()) == set(expected) | {'scripts/stgr_v3.py', 'src/sac_rwb/algos/v3_risk.py'},
            'Source inventory changed')
    return old


def jobs(plan, methods):
    for phase in ('train', 'test'):
        for method, seed, flow in matrix(plan['protocol'], phase):
            if method in methods:
                yield phase, method, seed, flow


def completion_files(out, phase):
    names = ['result.json', 'rewards.jsonl.gz']
    if phase == 'train':
        names += ['training.jsonl', 'online-data/counts.json', 'online-data/storage.json',
                  'online-data/samples.jsonl.xz', 'online-data/events.jsonl.xz']
        names.extend('{}-episode-{:04d}.json'.format(kind, epoch)
                     for kind in ('reward', 'metrics') for epoch in range(200))
    else:
        names.append('test-curves.csv')
    return {name: sha(out / name) for name in names}


def checked(root, plan, phase, method, seed, flow, seal=False):
    out = destination(root, phase, method, seed, flow)
    require(out.resolve() == out, 'Redirected output: ' + str(out))
    result = check_result(plan, phase, method, seed, flow, out)
    if phase == 'test' and method != 'fcfs':
        model = read(destination(root, 'train', method, seed, None) / 'result.json')
        if method == 'mixed':
            require(result['checkpoint_sha256'] == model['checkpoint_files']['checkpoint.pkl'], out)
        else:
            require(result['actor_sha256'] == model['actor_sha256'] and
                    result.get('risk_sha256') == model.get('risk_sha256'), out)
    if method in NEW and phase == 'train':
        paired = read(BASE / 'online/s0' / str(seed) / 'result.json')
        require(result['initial_actor_sha256'] == paired['initial_actor_sha256']
                and result['risk_v3'] == plan['protocol']['risk_v3']
                and result['network_config']['action_encoding'] == 'explicit-mask-v3'
                and result['sac_updates'] == result['risk_update_attempts'] == 19801
                and 0 < result['risk_updates'] <= result['risk_update_attempts'], out)
        for epoch, scene in enumerate(plan['scenarios']['train']['train_schedule']):
            row = read(out / 'reward-episode-{:04d}.json'.format(epoch))
            require(row['traffic'] == scene['scenario_id']
                    and row['simulation_seed'] == seed + 1009 * epoch
                    and 'risk_diagnostics' in row, out)
        for name in ('training.jsonl', 'rewards.jsonl.gz', 'online-data/counts.json',
                     'online-data/samples.jsonl.xz', 'online-data/events.jsonl.xz'):
            require((out / name).stat().st_size > 0, out / name)
    if method in NEW:
        receipt = out / 'v3-complete.json'
        if seal:
            require(not receipt.exists(), receipt)
            atomic_json(receipt, completion_files(out, phase))
        else:
            require(read(receipt) == completion_files(out, phase), 'Incomplete or changed: ' + str(out))
    return result


def inventory(old):
    # Pinned LF-normalized subset of the V2 audit. The server need not have
    # the local analysis directory. Binary checkpoints and journals stay exact.
    entries = {}
    tasks = {}
    for job in jobs(old, REUSE):
        phase, method, seed, flow = job
        out = destination(BASE, *job)
        result = checked(BASE, old, *job)
        names = ['result.json']
        if phase == 'test':
            names += ['test-curves.csv', result['physical_file']]
        else:
            names += ['checkpoint.pkl' if method == 'mixed' else 'actor.pth']
            if method == 'mixed':
                names.append('training-summary.json')
            else:
                names.extend('{}-episode-{:04d}.json'.format(kind, i)
                             for kind in ('metrics', 'reward') for i in range(200))
        for name in names:
            path = out / name
            entries[path.relative_to(ROOT).as_posix()] = (
                digest(lf(path)) if path.suffix in ('.json', '.csv') else sha(path))
        tasks[out.relative_to(ROOT).as_posix()] = sha(out / 'result.json')
    require(canonical_hash(entries) == INDEX_DIGEST, 'V2 artifacts differ from audited inventory')
    require(len(tasks) == 45, 'Incomplete V2 task inventory')
    return dict(source_run=BASE.name, source_digest=BASE_DIGEST, index_digest=INDEX_DIGEST,
                tasks=tasks, audited_files=entries, reused_methods=list(REUSE), new_methods=list(NEW))


def frozen(run, old, manifest, create):
    # Copy only immutable scenario inputs, rebasing absolute SUMO paths.
    network = ROOT / 'src/sac_rwb/real_data' / Path(old['scenarios']['train']['network']).name
    require(sha(network) == old['network_sha256'], 'Network mismatch')
    scenes = {k: deepcopy(v) for k, v in old['scenarios'].items() if not k.startswith('validation-')}
    train = scenes['train']
    files = {}
    seen = set()
    for scene in list(scenes.values()) + train['train_schedule']:
        directory = Path(scene['config']).parent.name
        cfg = run / 'scenarios' / directory / 'osm.sumocfg'
        scene.update(config=str(cfg), network=str(network))
        if directory in seen:
            continue
        route = cfg.with_name('routes.xml')
        for target in (route, cfg):
            rel = target.relative_to(run).as_posix()
            raw = lf(BASE / rel)
            require(digest(raw) == old['files'][rel], rel)
            if target == cfg:
                xml = ET.fromstring(raw)
                xml.find('./input/net-file').set('value', str(network))
                xml.find('./input/route-files').set('value', str(route))
                raw = ET.tostring(xml, encoding='utf-8')
            if create:
                target.parent.mkdir(parents=True, exist_ok=True)
                with target.open('xb') as stream:
                    stream.write(raw)
            require(target.resolve() == target and sha(target) == digest(raw), target)
            files[rel] = digest(raw)
        seen.add(directory)
    for scene in list(scenes.values()) + train['train_schedule']:
        if scene is not train:
            key = Path(scene['config']).with_name('routes.xml').relative_to(run).as_posix()
            require(files[key] == scene['scenario_id'], scene['config'])
    train['scenario_id'] = canonical_hash(train['train_schedule'])
    p = deepcopy(old['protocol'])
    # Keep profile=stgr-v2 for the unchanged common schedule and delayed credit.
    p.update(implementation_revision='stgr-v3',
             risk_v3=dict(mapping='bounded-excess-v3', tau=.10, eta=.15,
                          action_encoding='explicit-mask-v3'), reuse_digest=canonical_hash(manifest))
    plan = dict(protocol=p, scenarios=scenes, source_sha256=sources(),
                network_sha256=old['network_sha256'], files=files)
    p['run_binding'] = binding(run, plan)
    return dict(plan, digest=canonical_hash(plan))

def load_plan(run, old, manifest):
    require(read(run / 'reuse-manifest.json') == manifest, 'Reuse inventory changed')
    expected = frozen(run, old, manifest, False)
    require(read(run / 'plan.json') == expected, 'Frozen V3 plan, source or scenario changed')
    return expected


def execute(run, job, device):
    # Each new task runs in a fresh process. No baseline or validation worker.
    old = baseline()
    plan = load_plan(run, old, read(run / 'reuse-manifest.json'))
    require(job in set(jobs(plan, NEW)), 'Job outside V3 risk matrix')
    phase, method, seed, flow = job
    model = destination(run, 'train', method, seed, None)
    out = destination(run, *job)
    require(out.resolve() == out and not out.exists(), out)
    if phase == 'test':
        checked(run, plan, 'train', method, seed, None)
    import p5_worker
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(str(out))
    if phase == 'train':
        p5_worker.train(plan['protocol'], plan['scenarios']['train'], method, seed,
                        out, device, run / 'tensorboard')
    else:
        p5_worker.evaluate(plan['protocol'], plan['scenarios']['test-' + flow],
                           method, seed, model, out, device)
        from export_test_curves import export
        export(out, out / 'test-curves.csv')
    checked(run, plan, *job, seal=True)


def training_rows(out, method, seed, source):
    # Wang's author reward must remain separate from SAC/PPO rewards.
    mixed = read(out / 'training-summary.json') if method == 'mixed' else None
    for epoch, scene in enumerate(source['scenarios']['train']['train_schedule']):
        if mixed is not None:
            summary = mixed[epoch]
            metrics = summary['metrics']
            data = {key: summary[key] for key in ('author_reward_sum', 'physical_reward_sum',
                                                  'agent_transitions', 'shield_overrides')}
        else:
            summary = read(out / 'reward-episode-{:04d}.json'.format(epoch))
            metrics = read(out / 'metrics-episode-{:04d}.json'.format(epoch))
            data = {key: value for key, value in summary.items() if key.startswith(
                ('reward_', 'efficiency_reward_', 'risk_reward_', 'collision_reward_'))}
            if 'risk_diagnostics' in summary:
                data['risk_diagnostics'] = json.dumps(summary['risk_diagnostics'], sort_keys=True)
        require(summary['traffic'] == scene['scenario_id']
                and summary['simulation_seed'] == seed + 1009 * epoch, out)
        data.update(metrics)
        data.update(method=method, seed=seed, epoch=epoch + 1, source_run=out.parents[2].name,
                    copies=scene['copies'], offset=scene['offset'], simulation_seed=summary['simulation_seed'])
        yield data


def write_table(output, rows):
    tmp = output.with_suffix('.{}.tmp'.format(time.time_ns()))
    with tmp.open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        writer.writeheader()
        writer.writerows(rows)
    tmp.replace(output)


def publish(run, plan, old, group):
    # A common analysis index without copying V2 weights or relabelling their protocol.
    rows, epochs = [], []
    for job in jobs(plan, GROUPS[group]):
        phase, method, seed, flow = job
        root, source = (BASE, old) if method in REUSE else (run, plan)
        result = checked(root, source, *job)
        out = destination(root, *job)
        row = dict(method=method, phase=phase, seed=seed, flow=flow,
                   source_run=root.name, result_path=(out / 'result.json').relative_to(ROOT).as_posix(),
                   protocol_sha256=result['protocol_sha256'], result_sha256=sha(out / 'result.json'))
        if phase == 'test':
            row.update(result['metrics'])
        else:
            row['decision_steps'] = result['decision_steps']
            epochs.extend(training_rows(out, method, seed, source))
        rows.append(row)
    write_table(run / (group + '-results.csv'), rows)
    write_table(run / (group + '-epochs.csv'), epochs)


def launch(run, group, device):
    old = baseline()
    manifest = inventory(old)
    if not run.exists():
        run.mkdir()
        plan = frozen(run, old, manifest, True)
        atomic_json(run / 'reuse-manifest.json', manifest)
        atomic_json(run / 'plan.json', plan)
    plan = load_plan(run, old, manifest)
    logs = run / 'logs'
    logs.mkdir(exist_ok=True)
    for job in jobs(plan, GROUPS[group]):
        phase, method, seed, flow = job
        if method in REUSE:
            print('REUSE verified', destination(BASE, *job))
            continue
        out = destination(run, *job)
        if out.exists():
            checked(run, plan, *job)
            print('SKIP verified', out)
            continue
        args = [phase, method, str(seed)] + ([flow] if flow else [])
        log = logs / ('-'.join(args) + '-' + str(time.time_ns()) + '.log')
        print('RUN', job, log, flush=True)
        with log.open('x') as stream:
            subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                            run.name, group, '--device', device, '--worker'] + args,
                           cwd=str(ROOT), stdout=stream, stderr=subprocess.STDOUT, check=True)
        checked(run, plan, *job)
    load_plan(run, old, inventory(old))
    publish(run, plan, old, group)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run')
    parser.add_argument('group', choices=GROUPS)
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cuda')
    parser.add_argument('--worker', nargs='+', help=argparse.SUPPRESS)
    args = parser.parse_args()
    require(re.fullmatch(r'stgr-v3-[a-zA-Z0-9_-]+', args.run), 'Invalid V3 name')
    run = ROOT / 'experiments' / args.run
    require(run.resolve() == run, 'Invalid V3 output path')
    if args.worker:
        phase, method, seed, *flows = args.worker
        require(method in GROUPS[args.group] and len(flows) <= 1, 'Invalid worker arguments')
        execute(run, (phase, method, int(seed), flows[0] if flows else None), args.device)
    else:
        launch(run, args.group, args.device)
