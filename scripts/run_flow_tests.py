"""Frozen evaluation only. Without --run-dir, verify inputs without importing SUMO."""
import argparse
from collections import defaultdict
from copy import deepcopy
import csv
import hashlib
from io import BytesIO
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src/sac_rwb'))
JOINT = 'joint-20261208T141950408833973'
RUNS = dict(m1=JOINT, ppo=JOINT, fcfs=JOINT, mixed='wang-common-200-v1',
            s0='ablation-s0-20261216T121037410995Z',
            b0='ablation-b0-rwb-20261217T015456962014Z',
            a_b='ablation-a_b-20261217T122904084226Z')
SEEDS = (11, 23, 37)
STEPS = 2000
FLOWS = {'flow-0': 1., 'flow-1': .75, 'flow-2': 1.25}
BASE = ROOT / 'experiments' / JOINT
INPUT = BASE / 'scenarios/test-nominal'
METRICS = ('reference_cr_percent', 'aql', 'awt', 'mean_speed', 'arrived',
           'successful_arrivals', 'departed', 'unfinished_departed_vehicles',
           'collision_pair_events', 'collision_events_per_1000_departed',
           'collision_vehicle_fraction', 'completion_fraction', 'mean_network_vehicles',
           'vehicles_per_lane_km')


def read(path):
    return json.loads(path.read_text(encoding='utf8'))


def write(path, data):
    with path.open('x', encoding='utf8') as stream:
        json.dump(data, stream, indent=2, allow_nan=False)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, item):
    if not ok:
        raise ValueError('Frozen evaluation mismatch: ' + str(item))


def model(method, seed):
    source = ROOT / 'experiments' / RUNS[method]
    plan = read(source / 'plan.json')
    protocol = plan['protocol']
    signature = digest(json.dumps(protocol, sort_keys=True).encode())
    require(signature == plan['protocol_sha256'] and protocol['metric_schema'] == 'reference-cr-v1'
            and protocol['reward_version'] == 'physical-progress-v4', source)
    baseline = read(BASE / 'plan.json')
    for split in ('train', 'test-nominal'):
        require(plan['scenarios'][split]['scenario_id'] ==
                baseline['scenarios'][split]['scenario_id'], split)
        route = source / 'scenarios' / split / 'routes.xml'
        require(digest(route.read_bytes().replace(b'\r\n', b'\n')) ==
                plan['scenarios'][split]['scenario_id'], route)
    if method == 'fcfs':
        return protocol, None, {}
    folder = source / 'online' / method / str(seed)
    result = read(folder / 'result.json')
    require(result['completed'] and result['variant'] == method and result['seed'] == seed
            and result['decision_steps'] == 200000 and result['protocol_sha256'] == signature, folder)
    if method == 'mixed':
        files = {'checkpoint.pkl': result['checkpoint_files']['checkpoint.pkl']}
    else:
        files = {'actor.pth': result['actor_sha256']}
        if method not in ('s0', 'ppo'):
            files['risk.pth'] = result['risk_sha256']
    for name, expected in files.items():
        require(digest((folder / name).read_bytes()) == expected, folder / name)
    return protocol, folder, files


def routes(raw, factor):
    root = ET.fromstring(raw)
    flows = root.findall('flow')
    require(len(flows) == 2 and all(float(f.get('vehsPerHour')) == 100 for f in flows), INPUT)
    vehicles = root.findall('vehicle')
    if factor != 1:
        for flow in flows:
            flow.set('vehsPerHour', str(100 * factor))
        # Systematic sampling within each ordered route, independent of policy/seed.
        groups = defaultdict(list)
        for vehicle in vehicles:
            groups[vehicle.find('route').get('edges')].append(vehicle)
        root[:] = [node for node in root if node.tag != 'vehicle']
        selected = []
        for group in groups.values():
            for i, vehicle in enumerate(group):
                fourth = i % 4 == 3
                if not fourth or factor > 1:
                    selected.append(vehicle)
                if fourth and factor > 1:
                    extra = deepcopy(vehicle)
                    extra.set('id', 'extra_' + vehicle.get('id'))
                    t = (float(group[i-1].get('depart')) + float(vehicle.get('depart'))) / 2
                    extra.set('depart', '%.3f' % t)
                    selected.append(extra)
        vehicles = sorted(selected, key=lambda v: float(v.get('depart')))
        require(len(set(v.get('id') for v in vehicles)) == len(vehicles), 'vehicle ids')
        root.extend(vehicles)
        buffer = BytesIO()
        ET.ElementTree(root).write(buffer, encoding='utf-8', xml_declaration=True)
        raw = buffer.getvalue()
    scheduled = sum(float(v.get('depart')) < STEPS for v in vehicles)
    periodic = sum(math.ceil((STEPS - float(f.get('begin'))) * float(f.get('vehsPerHour')) / 3600)
                   for f in flows)
    return raw, dict(explicit=scheduled, periodic=periodic, total=scheduled + periodic)


def prepare(run):
    base = read(BASE / 'plan.json')
    network = ROOT / 'src/sac_rwb/real_data/CSeditClean_1.net_threelegs.xml'
    require(digest(network.read_bytes()) == base['input_sha256'][network.name], network)
    raw = (INPUT / 'routes.xml').read_bytes().replace(b'\r\n', b'\n')
    nominal = base['scenarios']['test-nominal']
    require(digest(raw) == nominal['scenario_id'], INPUT)
    cfg = INPUT / 'osm.sumocfg'
    require(digest(cfg.read_bytes().replace(b'\r\n', b'\n')) ==
            base['scenario_sha256'][nominal['config']], cfg)
    scenes = {}
    for flow, factor in FLOWS.items():
        data, counts = routes(raw, factor)
        print(flow, counts, flush=True)
        folder = run / 'scenarios' / flow if run else INPUT
        config = ET.parse(str(cfg))
        config.find('input/net-file').set('value', str(network))
        config.find('input/route-files').set('value', str(folder / 'routes.xml'))
        if run:
            folder.mkdir(parents=True)
            (folder / 'routes.xml').write_bytes(data)
            config.write(str(folder / 'osm.sumocfg'), encoding='utf-8', xml_declaration=True)
        scenes[flow] = dict(nominal, density=flow, density_multiplier=factor,
                            density_scope='periodic and explicit demand', scheduled=counts,
                            demand_elements=len(ET.fromstring(data).findall('vehicle')) + 2,
                            config=str(folder / 'osm.sumocfg'), network=str(network),
                            scenario_id=digest(data), evaluation_steps=STEPS)
    jobs = []
    for method in RUNS:
        for seed in SEEDS:
            protocol, folder, files = model(method, seed)
            for flow in FLOWS:
                jobs.append(dict(method=method, seed=seed, flow=flow, files=files,
                                 model_dir=str(folder) if folder else None,
                                 protocol_sha256=digest(json.dumps(protocol, sort_keys=True).encode()),
                                 output='closed-loop/{}/{}/{}'.format(method, flow, seed)))
    require(len(set(j['output'] for j in jobs)) == 63, 'matrix')
    print('63 jobs, 18 final checkpoint sets verified', flush=True)
    lane_km = sum(float(lane.get('length')) for lane in
                  ET.parse(str(network)).findall('edge/lane')) / 1000
    return dict(scenes=scenes, jobs=jobs, lane_km=lane_km)


def worker(run, index, device):
    plan = read(run / 'plan.json')
    job = plan['jobs'][index]
    method, seed = job['method'], job['seed']
    scene = plan['scenes'][job['flow']]
    protocol, folder, files = model(method, seed)
    require(files == job['files'] and job['protocol_sha256'] ==
            digest(json.dumps(protocol, sort_keys=True).encode()), job)
    require(digest(Path(scene['config']).with_name('routes.xml').read_bytes()) ==
            scene['scenario_id'] and scene['evaluation_steps'] == STEPS, scene)
    out = run / job['output']
    if method == 'mixed':
        from algos.mixed_author.adapter import create_adapter
        spec = dict(protocol['mixed'], tensorboard_root=str(out / 'tensorboard'))
        create_adapter(spec, device).evaluate(protocol, scene, seed, folder, out, device)
    else:
        out.mkdir(parents=True)
        os.chdir(str(out))
        if method in ('ppo', 'fcfs'):
            from original_worker import evaluate_system as evaluate
        else:
            from p5_worker import evaluate
        evaluate(protocol, scene, method, seed, folder, out, device)
    from export_test_curves import export
    export(out, out / 'test-curves.csv')
    r = read(out / 'result.json')
    require(r['variant'] == method and r['density'] == job['flow'] and r['evaluation_seed'] == seed
            and r['scenario_id'] == scene['scenario_id'] and r['metrics']['simulation_steps'] == STEPS
            and r['protocol_sha256'] == job['protocol_sha256'], out)
    if method != 'mixed':
        from run_fresh_experiments import write_test_tensorboard
        write_test_tensorboard(out, out / 'tensorboard', r, STEPS)


def summarize(run, plan):
    groups = defaultdict(list)
    with (run / 'test-per-seed.csv').open('x', newline='') as stream:
        writer = csv.writer(stream)
        writer.writerow(('method', 'flow', 'seed', 'simulation_steps') + METRICS)
        for job in plan['jobs']:
            metrics = read(run / job['output'] / 'result.json')['metrics']
            metrics['mean_network_vehicles'] = metrics['vehicle_time_samples'] / STEPS
            metrics['vehicles_per_lane_km'] = metrics['mean_network_vehicles'] / plan['lane_km']
            key = job['method'], job['flow']
            groups[key].append(metrics)
            writer.writerow((*key, job['seed'], STEPS, *(metrics[k] for k in METRICS)))
    summary = {}
    for (method, flow), rows in groups.items():
        stats = summary.setdefault(method, {})[flow] = {}
        for k in METRICS:
            values = [r[k] for r in rows if r[k] is not None]
            stats[k] = dict(n=len(values), mean=statistics.mean(values) if len(values)==3 else None,
                            sample_sd=statistics.stdev(values) if len(values)==3 else None)
    write(run / 'summary.json', summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run-dir', type=Path)
    parser.add_argument('--device', choices=('cuda', 'cpu'), default='cuda')
    parser.add_argument('--worker', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    run = args.run_dir.resolve() if args.run_dir else None
    if args.worker is not None:
        return worker(run, args.worker, args.device)
    if run:
        run.mkdir(parents=True, exist_ok=False)
    plan = prepare(run)
    if not run:
        return
    write(run / 'plan.json', plan)
    for index, job in enumerate(plan['jobs']):
        print(index+1, job['output'], flush=True)
        with (run / ('job-%02d.log' % index)).open('x') as log:
            subprocess.run([sys.executable, '-u', '-B', str(Path(__file__).resolve()),
                            '--run-dir', str(run), '--device', args.device, '--worker', str(index)],
                           check=True, stdout=log, stderr=subprocess.STDOUT, cwd=str(run))
    summarize(run, plan)


if __name__ == '__main__':
    main()
