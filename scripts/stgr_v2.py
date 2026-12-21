"""Prepare a frozen v2 plan or run ONE explicit job in a new directory."""
import argparse
import csv
from copy import deepcopy
from io import BytesIO
import os
from pathlib import Path
import random
import re
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
from algos.experiment_scope import ALL_VARIANTS, validate_fresh_protocol
from algos.mixed_author.protocol import atomic_json, canonical_hash, read, sha, sources
from run_flow_tests import FLOWS, routes


def protocol():
    p = read(ROOT / 'plan/fresh_experiments.json')
    validate_fresh_protocol(p)
    manifest_path = ROOT / 'src/sac_rwb/algos/mixed_author/source_manifest.json'
    manifest = read(manifest_path)
    p.update(profile='stgr-v2', implementation_revision='stgr-v2',
             experiments=list(ALL_VARIANTS), risk_variants=['m1', 'b0', 'a_b'],
             policy_variants=[m for m in ALL_VARIANTS if m != 'fcfs'],
             system_references_required=['ppo', 'mixed', 'fcfs'],
             metric_schema='reference-cr-v2', risk_training_mode='balanced-plus-natural-v2',
             risk_training='event-balanced BCE plus natural prior-corrected BCE',
             training_reward='delayed-vehicle-onset-v2 for SAC/PPO; Wang author reward',
             mixed=dict(execution='common', source_revision=manifest['source_revision'],
                        source_manifest_sha256=sha(manifest_path)),
             acceptance='200000 decision steps; fixed final policy; paired 3600-step evaluations')
    p['online'].update(credit=dict(horizon=10, decay=.2, penalty=10.),
                       passive_distance=90., calibration_weight=1.)
    p['evaluation'].update(simulation_steps=3600, densities=FLOWS)
    return p


def training_routes(raw, offset, copies):
    # Rotate a full hour of departures, without inheriting unfinished vehicles.
    root = ET.fromstring(raw)
    vehicles = list(root.findall('vehicle'))
    root[:] = [node for node in root if node.tag != 'vehicle']
    for flow in root.findall('flow'):
        flow.set('vehsPerHour', str(float(flow.get('vehsPerHour')) * copies))
    expanded = []
    for vehicle in vehicles:
        for index in range(copies):
            item = deepcopy(vehicle)
            if index:
                item.set('id', 'v2_{}_{}'.format(index, vehicle.get('id')))
            time = (float(vehicle.get('depart')) - offset + index / copies) % 3600
            item.set('depart', '{:.3f}'.format(time))
            expanded.append(item)
    if len({v.get('id') for v in expanded}) != len(expanded):
        raise ValueError('Duplicate training vehicle IDs')
    root.extend(sorted(expanded, key=lambda v: float(v.get('depart'))))
    # Python 3.7 supports xml_declaration on ElementTree.write only.
    data = BytesIO()
    ET.ElementTree(root).write(data, encoding='utf-8', xml_declaration=True)
    return data.getvalue()


def scenario(base, directory, data, **extra):
    directory.mkdir()
    route = directory / 'routes.xml'
    route.write_bytes(data)
    cfg = ET.parse(base['config'])
    cfg.find('./input/route-files').set('value', str(route))
    config = directory / 'osm.sumocfg'
    cfg.write(str(config), encoding='utf-8', xml_declaration=True)
    return dict(config=str(config), scenario_id=sha(route), network=base['network'],
                metric_schema='reference-cr-v2', **extra)


def prepare(run):
    from algos.p4_data import create_scenarios
    p = protocol()
    run.mkdir(parents=True, exist_ok=False)
    folder = run / 'scenarios'
    base = create_scenarios(ROOT / 'src/sac_rwb/real_data', folder)['scenarios']
    train = base['train']
    raw = (folder / 'train/routes.xml').read_bytes()
    pool = [scenario(train, folder / 'train-{}-{}'.format(offset, copies),
                     training_routes(raw, offset, copies), offset=offset, copies=copies)
            for copies in (1, 2, 3) for offset in (0, 1200, 2400)]
    rng = random.Random(104729)
    schedule = []
    while len(schedule) < p['online']['episodes']:
        schedule.extend(rng.sample(pool, len(pool)))
    schedule = schedule[:p['online']['episodes']]
    scenes = dict(train=dict(train, train_schedule=schedule, metric_schema=p['metric_schema'],
                             scenario_id=canonical_hash(schedule)))
    for split in ('validation', 'test'):
        raw = (folder / split / 'routes.xml').read_bytes()
        for flow, factor in FLOWS.items():
            name = split + '-' + flow
            data, _ = routes(raw, factor)
            scenes[name] = scenario(base[split], folder / name, data, density=flow,
                                    evaluation_steps=p['evaluation']['simulation_steps'])
    plan = dict(protocol=p, scenarios=scenes, source_sha256=sources(),
                network_sha256=sha(train['network']),
                files={x.relative_to(run).as_posix(): sha(x) for x in folder.rglob('*') if x.is_file()})
    check_splits(scenes, base)
    p['run_binding'] = binding(run, plan)
    atomic_json(run / 'plan.json', dict(plan, digest=canonical_hash(plan)))


def check_splits(scenes, base):
    # Re-read the generated XML: planning metadata alone cannot detect a wrong file.
    from algos.horizon_risk import route_hash
    seen = set()
    for split in ('train', 'validation', 'test'):
        expected = set(base[split]['route_hashes'])
        if not expected or seen.intersection(expected):
            raise ValueError('Overlapping or empty route split: ' + split)
        seen.update(expected)
        variants = (scenes['train']['train_schedule'] if split == 'train' else
                    [scenes[split + '-' + flow] for flow in FLOWS])
        for config, digest in {(v['config'], v['scenario_id']) for v in variants}:
            route = Path(config).with_name('routes.xml')
            cfg = ET.parse(config)
            if (cfg.find('./input/route-files').get('value') != str(route)
                    or cfg.find('./input/net-file').get('value') != base[split]['network']
                    or sha(route) != digest):
                raise ValueError('Scene paths or digest mismatch: ' + config)
            xml = ET.parse(str(route))
            paths = {route_hash(r.get('edges').split()) for r in xml.iter('route')}
            if paths != expected:
                raise ValueError('Unexpected route membership: ' + config)


def binding(run, plan):
    # Workers already persist and verify the protocol hash for every learned policy.
    return canonical_hash(dict(run=str(run.resolve()), scenes=plan['scenarios'],
                               source=plan['source_sha256'], network=plan['network_sha256'],
                               files=plan['files']))


def verify(run):
    plan = read(run / 'plan.json')
    signature = plan.pop('digest')
    expected = dict(protocol(), run_binding=binding(run, plan))
    if (canonical_hash(plan) != signature or plan['protocol'] != expected
            or sources() != plan['source_sha256']
            or sha(plan['scenarios']['train']['network']) != plan['network_sha256']
            or any(sha(run / path) != digest for path, digest in plan['files'].items())):
        raise ValueError('Frozen plan, code or input changed')
    return plan


def job(run, mode, method, seed, flow, device):
    plan = verify(run)
    p = plan['protocol']
    training = mode == 'train'
    if (method not in p['experiments'] or seed not in p['training_seeds']
            or (training and method == 'fcfs')):
        raise ValueError('Invalid training/evaluation job')
    scene = plan['scenarios']['train' if training else mode + '-' + flow]
    model = run / 'online' / method / str(seed)
    output = model if training else run / mode / method / flow / str(seed)
    if not training and method != 'fcfs':
        check_result(plan, 'train', method, seed, None, model)
    if output.exists():
        raise FileExistsError(str(output))
    tb = run / 'tensorboard'
    if method == 'mixed':
        from algos.mixed_author.adapter import create_adapter
        adapter = create_adapter(dict(p['mixed'], tensorboard_root=str(output / 'tensorboard')), device)
        if training:
            adapter.train(p, scene, seed, output, device)
        else:
            adapter.evaluate(p, scene, seed, model, output, device)
    else:
        import p5_worker as sac
        import original_worker as system
        output.mkdir(parents=True, exist_ok=False)
        os.chdir(str(output))
        if training and method == 'ppo':
            system.train_ppo(p, scene, seed, output, device, tb)
        elif training:
            sac.train(p, scene, method, seed, output, device, tb)
        elif method in ('fcfs', 'ppo'):
            system.evaluate_system(p, scene, method, seed, model, output, device)
        else:
            sac.evaluate(p, scene, method, seed, model, output, device)
    if not training:
        from export_test_curves import export
        export(output, output / 'test-curves.csv')
    check_result(plan, mode, method, seed, flow, output)


def check_result(plan, mode, method, seed, flow, output):
    p = plan['protocol']
    result = read(output / 'result.json')
    expected = dict(completed=True, variant=method, protocol_sha256=canonical_hash(p),
                    metric_schema=p['metric_schema'], implementation_revision=p['implementation_revision'])
    if mode == 'train':
        expected.update(seed=seed, decision_steps=p['online']['decision_steps'])
        counter = {'mixed': 'policy_updates', 'ppo': 'ppo_updates'}.get(method, 'sac_updates')
        if result.get(counter, 0) <= 0:
            raise ValueError('Missing policy updates: ' + str(output))
        if method in p['risk_variants'] and result.get('risk_updates', 0) <= 0:
            raise ValueError('Missing risk updates: ' + str(output))
        if method == 'mixed':
            files = {'checkpoint.pkl': result['checkpoint_files']['checkpoint.pkl']}
        else:
            files = {'actor.pth': result['actor_sha256']}
            if method in p['risk_variants']:
                files['risk.pth'] = result['risk_sha256']
        if any(sha(output / name) != digest for name, digest in files.items()):
            raise ValueError('Training weights differ from result: ' + str(output))
    else:
        scene = plan['scenarios'][mode + '-' + flow]
        expected.update(evaluation_seed=seed, density=flow, scenario_id=scene['scenario_id'])
        if (result['metrics']['simulation_steps'] != scene['evaluation_steps']
                or any(result.get(k, 0) != 0 for k in
                       ('sac_updates', 'risk_updates', 'ppo_updates', 'policy_updates'))
                or not (output / 'test-curves.csv').is_file()):
            raise ValueError('Incomplete or unfrozen evaluation: ' + str(output))
        physical = output / result['physical_file']
        if sha(physical) != result['physical_storage_sha256']:
            raise ValueError('Changed physical journal: ' + str(output))
        with (output / 'test-curves.csv').open(encoding='utf-8', newline='') as stream:
            count = 0
            for count, row in enumerate(csv.DictReader(stream), 1):
                if int(row['simulation_steps']) != count:
                    raise ValueError('Missing or unordered simulation steps: ' + str(output))
            if count != scene['evaluation_steps']:
                raise ValueError('Truncated evaluation curve: ' + str(output))
    if any(result.get(k) != v for k, v in expected.items()):
        raise ValueError('Wrong result identity or protocol: ' + str(output))
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run', help='New run name under experiments, beginning with stgr-v2-')
    sub = parser.add_subparsers(dest='mode', required=True)
    sub.add_parser('prepare')
    for mode in ('train', 'validation', 'test'):
        cmd = sub.add_parser(mode)
        cmd.add_argument('method', choices=ALL_VARIANTS)
        cmd.add_argument('seed', type=int)
        if mode != 'train':
            cmd.add_argument('flow', choices=FLOWS)
        cmd.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    if not re.fullmatch('stgr-v2-[a-zA-Z0-9_-]+', args.run):
        parser.error('Invalid run name')
    run = ROOT / 'experiments' / args.run
    if run.resolve().parent != ROOT / 'experiments':
        parser.error('Invalid output location')
    if args.mode == 'prepare':
        prepare(run)
    else:
        job(run, args.mode, args.method, args.seed, getattr(args, 'flow', None), args.device)


if __name__ == '__main__':
    main()
